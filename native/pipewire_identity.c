/* Experimental registry and bounded-frame probe, isolated fixture only.
 * The caller supplies an already-connected socket and the expected identity.
 * No connection by name, node selection by name, or fallback.
 */
#include <pipewire/pipewire.h>
#include <pipewire/permission.h>
#include <spa/param/video/format-utils.h>
#include <spa/param/buffers.h>
#include <spa/buffer/meta.h>
#include <time.h>
#include <spa/pod/builder.h>
#include <errno.h>
#include <stdint.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define WIDTH 320u
#define HEIGHT 240u
#define STRIDE (WIDTH * 4u)
#define PADDED_STRIDE (STRIDE + 64u)
#define FIXTURE_OFFSET 64u
#define MAX_FRAMES 3u
#define MAX_FRAME_AGE_NS INT64_C(2000000000)

struct probe {
    struct pw_main_loop *loop;
    uint32_t node;
    uint64_t serial;
    int seq;
    int matched, invalid, synced;
    struct pw_core *core;
    struct pw_stream *stream;
    uint32_t link_id;
    int frame_mode, format_ok, frame_seen, link_seen, stream_started;
    uint64_t digests[MAX_FRAMES];
    unsigned frame_count, frame_limit;
    int hold_after_first, require_fresh;
    int64_t first_pts, last_pts;
    uint64_t last_sequence;
    enum spa_video_format pixel_format;
    uint32_t stride;
    uint32_t expected_offset;
};

static int parse_uint(const char *s, uint64_t limit, uint64_t *value)
{
    if (!s || !*s || strlen(s) > 20 || strspn(s, "0123456789") != strlen(s))
        return 0;
    errno = 0;
    char *end;
    uintmax_t n = strtoumax(s, &end, 10);
    if (errno || *end || n > limit)
        return 0;
    *value = n;
    return 1;
}

static void global(void *userdata, uint32_t id, uint32_t permissions,
                   const char *type, uint32_t version, const struct spa_dict *props)
{
    struct probe *p = userdata;
    (void)version;
    if (p->frame_mode && p->stream && type &&
            !strcmp(type, PW_TYPE_INTERFACE_Link) && props) {
        uint64_t input, output;
        const char *in = spa_dict_lookup(props, PW_KEY_LINK_INPUT_NODE);
        const char *out = spa_dict_lookup(props, PW_KEY_LINK_OUTPUT_NODE);
        if (parse_uint(in, UINT32_MAX-1, &input) &&
                input == pw_stream_get_node_id(p->stream)) {
            if (p->link_seen || !parse_uint(out, UINT32_MAX-1, &output) || output != p->node) {
                p->invalid = 1;
                pw_main_loop_quit(p->loop);
            } else {
                p->link_seen = 1;
                p->link_id = id;
            }
        }
    }
    if (id != p->node)
        return;
    if (p->matched || !type || strcmp(type, PW_TYPE_INTERFACE_Node) ||
        !(permissions & PW_PERM_R) || !props) {
        p->invalid = 1;
        return;
    }
    const char *serial = spa_dict_lookup(props, PW_KEY_OBJECT_SERIAL);
    const char *media = spa_dict_lookup(props, PW_KEY_MEDIA_CLASS);
    uint64_t actual;
    if (!parse_uint(serial, UINT64_MAX, &actual) || actual != p->serial ||
        !media || (strcmp(media, "Video/Source") && strcmp(media, "Stream/Output/Video"))) {
        p->invalid = 1;
        return;
    }
    p->matched = 1;
}

static void removed(void *userdata, uint32_t id)
{
    struct probe *p = userdata;
    if (id == p->node || (p->link_seen && id == p->link_id)) {
        p->invalid = 1;
        pw_main_loop_quit(p->loop);
    }
}

static void done(void *userdata, uint32_t id, int seq)
{
    struct probe *p = userdata;
    if (id == PW_ID_CORE && seq == p->seq) {
        p->synced = 1;
        pw_main_loop_quit(p->loop);
    }
}

static void error(void *userdata, uint32_t id, int seq, int res, const char *message)
{
    struct probe *p = userdata;
    (void)id; (void)seq; (void)res; (void)message;
    p->invalid = 1;
    pw_main_loop_quit(p->loop);
}

static void stream_state(void *userdata, enum pw_stream_state old,
                         enum pw_stream_state state, const char *message)
{
    struct probe *p = userdata;
    (void)old; (void)message;
    if (state == PW_STREAM_STATE_STREAMING)
        p->stream_started = 1;
    if (state == PW_STREAM_STATE_ERROR || state == PW_STREAM_STATE_UNCONNECTED ||
            (p->stream_started && state == PW_STREAM_STATE_PAUSED)) {
        p->invalid = 1;
        pw_main_loop_quit(p->loop);
    }
}

/* This experiment assumes a shared local CLOCK_MONOTONIC timebase.
 * A compositor's PTS clock has not yet been qualified. */
static int64_t monotonic_ns(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0 ||
            t.tv_sec < 0 || (uint64_t)t.tv_sec > (INT64_MAX - 999999999) / INT64_C(1000000000))
        return -1;
    return (int64_t)t.tv_sec * INT64_C(1000000000) + t.tv_nsec;
}

static int fresh_pts(int64_t pts, int64_t now)
{
    return pts > 0 && now >= pts && now - pts <= MAX_FRAME_AGE_NS;
}

static int validate_header(struct probe *p, const struct spa_buffer *buf)
{
    const struct spa_meta_header *h = spa_buffer_find_meta_data(
        buf, SPA_META_Header, sizeof(*h));
    if (!h || h->flags != 0 || !fresh_pts(h->pts, monotonic_ns()) ||
            (p->frame_count && (h->seq <= p->last_sequence || h->pts <= p->last_pts)))
        return 0;
    if (!p->frame_count)
        p->first_pts = h->pts;
    p->last_pts = h->pts;
    p->last_sequence = h->seq;
    return 1;
}

static void format_changed(void *userdata, uint32_t id, const struct spa_pod *param)
{
    struct probe *p = userdata;
    if (id != SPA_PARAM_Format)
        return;
    uint32_t type, subtype;
    struct spa_video_info_raw info = {0};
    if (!param && !p->format_ok)
        return;
    if (!param || spa_format_parse(param, &type, &subtype) < 0 ||
            type != SPA_MEDIA_TYPE_video || subtype != SPA_MEDIA_SUBTYPE_raw ||
            spa_format_video_raw_parse(param, &info) < 0 ||
            info.format != p->pixel_format || info.size.width != WIDTH ||
            info.size.height != HEIGHT) {
        p->invalid = 1;
        pw_main_loop_quit(p->loop);
        return;
    }
    if (p->format_ok)
        return;
    uint8_t bytes[512];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(bytes, sizeof(bytes));
    const struct spa_pod *params[] = {
        spa_pod_builder_add_object(&b, SPA_TYPE_OBJECT_ParamBuffers, SPA_PARAM_Buffers,
            SPA_PARAM_BUFFERS_buffers, SPA_POD_CHOICE_RANGE_Int(4, 2, 8),
            SPA_PARAM_BUFFERS_blocks, SPA_POD_Int(1),
            SPA_PARAM_BUFFERS_size, SPA_POD_Int(p->stride * HEIGHT + p->expected_offset),
            SPA_PARAM_BUFFERS_stride, SPA_POD_Int(p->stride),
            SPA_PARAM_BUFFERS_dataType, SPA_POD_CHOICE_FLAGS_Int(
                (1u << SPA_DATA_MemFd) | (1u << SPA_DATA_MemPtr))),
        p->require_fresh ? spa_pod_builder_add_object(&b, SPA_TYPE_OBJECT_ParamMeta, SPA_PARAM_Meta,
            SPA_PARAM_META_type, SPA_POD_Id(SPA_META_Header),
            SPA_PARAM_META_size, SPA_POD_Int(sizeof(struct spa_meta_header))) : NULL
    };
    if (!params[0] || (p->require_fresh && !params[1]) ||
            pw_stream_update_params(p->stream, params, p->require_fresh ? 2 : 1) < 0) {
        p->invalid = 1;
        pw_main_loop_quit(p->loop);
        return;
    }
    p->format_ok = 1;
}

static void frame_process(void *userdata)
{
    struct probe *p = userdata;
    struct pw_buffer *b = pw_stream_dequeue_buffer(p->stream);
    if (!b)
        return;
    struct spa_buffer *buf = b->buffer;
    int reached_barrier = 0;
    /* A buffer may arrive before the link announcement. Drop it without
     * inspecting pixels; a subsequent buffer needs confirmed identity. */
    if (p->frame_count < p->frame_limit && !p->invalid && p->format_ok && p->link_seen &&
            !(p->hold_after_first && p->frame_count != 0)) {
        if (!buf || buf->n_datas != 1) {
            p->invalid = 1;
        } else {
            const struct spa_data *d = &buf->datas[0];
            const struct spa_chunk *c = d->chunk;
            if (!d->data || !c || (d->type != SPA_DATA_MemFd && d->type != SPA_DATA_MemPtr)) {
                p->invalid = 1;
            } else if (c->size != 0) {
                if (c->stride != (int32_t)p->stride || c->offset > d->maxsize ||
                        (p->expected_offset && c->offset != p->expected_offset) ||
                        c->size != p->stride * HEIGHT || c->size > d->maxsize - c->offset ||
                        (c->flags & SPA_CHUNK_FLAG_CORRUPTED) ||
                        (p->require_fresh && !validate_header(p, buf))) {
                    p->invalid = 1;
                } else {
                    const uint8_t *pixels = (const uint8_t *)d->data + c->offset;
                    uint64_t hash = UINT64_C(14695981039346656037);
                    for (size_t y = 0; y < HEIGHT; y++)
                        for (size_t x = 0; x < WIDTH; x++) {
                            size_t i = y * p->stride + x * 4;
                            for (unsigned j = 0; j < 3; j++) {
                                /* Hash visible RGB only, excluding row padding and x. */
                                hash ^= pixels[i+(p->pixel_format == SPA_VIDEO_FORMAT_BGRx ? 2-j : j)];
                                hash *= UINT64_C(1099511628211);
                            }
                        }
                    p->digests[p->frame_count++] = hash;
                    if (p->hold_after_first && p->frame_count == 1)
                        reached_barrier = 1;
                    if (p->frame_count == p->frame_limit) {
                        p->frame_seen = 1;
                        /* Recheck queued registry removals before publishing any evidence. */
                        p->synced = 0;
                        p->seq = pw_core_sync(p->core, PW_ID_CORE, 0);
                        if (p->seq < 0)
                            p->invalid = 1;
                    }
                }
            }
        }
    }
    if (pw_stream_queue_buffer(p->stream, b) < 0)
        p->invalid = 1;
    if (p->invalid)
        pw_main_loop_quit(p->loop);
    else if (reached_barrier) {
        /* Fixture rendezvous only: the first buffer has been returned.
         * Leave the loop active to receive real registry/stream events,
         * but admit no further frames. No digest is disclosed. */
        fputs("fixture: first frame admitted\n", stderr);
        fflush(stderr);
    }
}

static int capture_frame(struct probe *p)
{
    static const struct pw_stream_events events = {
        PW_VERSION_STREAM_EVENTS, .state_changed = stream_state,
        .param_changed = format_changed, .process = frame_process
    };
    struct spa_hook listener;
    struct pw_properties *props = pw_properties_new(
        PW_KEY_NODE_NAME, "cvplay-isolated-capture",
        PW_KEY_MEDIA_TYPE, "Video", PW_KEY_MEDIA_CATEGORY, "Capture",
        PW_KEY_MEDIA_ROLE, "Screen", NULL);
    if (!props)
        return 1;
    p->stream = pw_stream_new(p->core, "cvplay-isolated-capture", props);
    if (!p->stream)
        return 1;
    pw_stream_add_listener(p->stream, &listener, &events, p);
    struct spa_rectangle size = SPA_RECTANGLE(WIDTH, HEIGHT);
    struct spa_fraction rate = SPA_FRACTION(10, 1);
    uint8_t bytes[512];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(bytes, sizeof(bytes));
    const struct spa_pod *params[] = {
        spa_pod_builder_add_object(&b, SPA_TYPE_OBJECT_Format, SPA_PARAM_EnumFormat,
            SPA_FORMAT_mediaType, SPA_POD_Id(SPA_MEDIA_TYPE_video),
            SPA_FORMAT_mediaSubtype, SPA_POD_Id(SPA_MEDIA_SUBTYPE_raw),
            SPA_FORMAT_VIDEO_format, SPA_POD_Id(p->pixel_format),
            SPA_FORMAT_VIDEO_size, SPA_POD_Rectangle(&size),
            SPA_FORMAT_VIDEO_framerate, SPA_POD_Fraction(&rate))
    };
    int result = 1;
    /* No auto-connect: the isolated test explicitly links the exact ports. */
    if (params[0] && pw_stream_connect(p->stream, PW_DIRECTION_INPUT, PW_ID_ANY,
            PW_STREAM_FLAG_MAP_BUFFERS, params, 1) >= 0) {
        p->synced = 0;
        if (pw_main_loop_run(p->loop) >= 0 && p->synced && p->frame_seen &&
                p->link_seen && !p->invalid &&
                (!p->require_fresh || fresh_pts(p->first_pts, monotonic_ns())))
            result = 0;
    }
    spa_hook_remove(&listener);
    pw_stream_destroy(p->stream);
    p->stream = NULL;
    return result;
}

static int hold_mode(const char *arg)
{
#ifdef CVPLAY_TEST_MIDBATCH
    return !strcmp(arg, "--frames-three-hold");
#else
    (void)arg;
    return 0;
#endif
}

int main(int argc, char **argv)
{
    uint64_t fd, node, serial;
    if ((argc != 4 && (argc != 5 || (strcmp(argv[4], "--frame") && strcmp(argv[4], "--frame-bgrx") && strcmp(argv[4], "--frame-padded") && strcmp(argv[4], "--frame-offset") && strcmp(argv[4], "--frames-three") && strcmp(argv[4], "--frames-fresh") && !hold_mode(argv[4])))) || !parse_uint(argv[1], INT_MAX, &fd) || fd < 3 ||
        !parse_uint(argv[2], UINT32_MAX-1, &node) || !node ||
        !parse_uint(argv[3], UINT64_MAX, &serial) || !serial)
        return 2;
    struct probe p = { .node = (uint32_t)node, .serial = serial, .frame_mode = argc == 5,
        .pixel_format = argc == 5 && !strcmp(argv[4], "--frame-bgrx")
            ? SPA_VIDEO_FORMAT_BGRx : SPA_VIDEO_FORMAT_RGBx,
        .stride = argc == 5 && !strcmp(argv[4], "--frame-padded") ? PADDED_STRIDE : STRIDE,
        .expected_offset = argc == 5 && !strcmp(argv[4], "--frame-offset") ? FIXTURE_OFFSET : 0,
        .frame_limit = argc == 5 && (!strcmp(argv[4], "--frames-three") || !strcmp(argv[4], "--frames-fresh") || hold_mode(argv[4])) ? MAX_FRAMES : 1u,
        .hold_after_first = argc == 5 && hold_mode(argv[4]),
        .require_fresh = argc == 5 && !strcmp(argv[4], "--frames-fresh") };
    struct pw_context *context = NULL;
    struct pw_core *core = NULL;
    struct pw_registry *registry = NULL;
    struct spa_hook core_listener, registry_listener;
    int result = 1, owns_fd = 1;
    static const struct pw_core_events core_events = {
        PW_VERSION_CORE_EVENTS, .done = done, .error = error
    };
    static const struct pw_registry_events registry_events = {
        PW_VERSION_REGISTRY_EVENTS, .global = global, .global_remove = removed
    };
    pw_init(NULL, NULL);
    p.loop = pw_main_loop_new(NULL);
    if (!p.loop)
        goto cleanup;
    context = pw_context_new(pw_main_loop_get_loop(p.loop), NULL, 0);
    if (!context)
        goto cleanup;
    /* PipeWire owns the supplied fd on success AND error. */
    owns_fd = 0;
    core = pw_context_connect_fd(context, (int)fd, NULL, 0);
    if (!core)
        goto cleanup;
    p.core = core;
    pw_core_add_listener(core, &core_listener, &core_events, &p);
    registry = pw_core_get_registry(core, PW_VERSION_REGISTRY, 0);
    if (!registry)
        goto cleanup;
    pw_registry_add_listener(registry, &registry_listener, &registry_events, &p);
    p.seq = pw_core_sync(core, PW_ID_CORE, 0);
    if (p.seq < 0)
        goto cleanup;
    /* The parent enforces an independent wall-clock timeout. */
    if (pw_main_loop_run(p.loop) >= 0 && p.synced && p.matched && !p.invalid)
        result = p.frame_mode ? capture_frame(&p) : 0;
cleanup:
    if (registry)
        pw_proxy_destroy((struct pw_proxy *)registry);
    if (core)
        pw_core_disconnect(core);
    if (context)
        pw_context_destroy(context);
    if (p.loop)
        pw_main_loop_destroy(p.loop);
    if (owns_fd)
        close((int)fd);
    pw_deinit();
    /* Teardown time also counts against the age budget at publication. */
    if (result == 0 && p.require_fresh && !fresh_pts(p.first_pts, monotonic_ns()))
        result = 1;
    if (result == 0) {
        if (p.frame_mode) {
            for (unsigned i = 0; i < p.frame_count; i++)
                printf("frame %u %u %016" PRIx64 "\n", WIDTH, HEIGHT, p.digests[i]);
        } else
            puts("verified");
    }
    return result;
}
