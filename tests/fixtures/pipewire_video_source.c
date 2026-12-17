/* Test-only node. Runs on the isolated daemon selected by the test.
 * It advertises a fixed raw-video format; --frames enables a synthetic pattern.
 */
#include <pipewire/pipewire.h>
#include <spa/param/video/format-utils.h>
#include <spa/pod/builder.h>
#include <spa/param/buffers.h>
#include <spa/buffer/meta.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#include <stdio.h>

struct fixture {
    struct pw_main_loop *loop;
    int failed, frames, format_ok;
    enum spa_video_format pixel_format;
    uint32_t stride;
    int bad_chunk;
    uint32_t offset;
    int bad_offset, bad_stride;
    int changing, later_fault;
    unsigned phase;
    int timestamp_mode;
    uint64_t sequence;
    int64_t previous_pts;
    struct pw_stream *stream;
    struct spa_source *timer;
};

static void state_changed(void *userdata, enum pw_stream_state old,
                          enum pw_stream_state state, const char *error)
{
    struct fixture *f = userdata;
    (void)old; (void)error;
    if (state == PW_STREAM_STATE_ERROR) {
        f->failed = 1;
        pw_main_loop_quit(f->loop);
    }
    if (!f->frames || !f->timer)
        return;
    struct timespec first = {0, 10000000}, interval = {0, 100000000};
    if (state == PW_STREAM_STATE_STREAMING)
        pw_loop_update_timer(pw_main_loop_get_loop(f->loop), f->timer, &first, &interval, false);
    else
        pw_loop_update_timer(pw_main_loop_get_loop(f->loop), f->timer, NULL, NULL, false);
}

static void tick(void *userdata, uint64_t expirations)
{
    struct fixture *f = userdata;
    (void)expirations;
    if (pw_stream_is_driving(f->stream))
        pw_stream_trigger_process(f->stream);
}

static void format_changed(void *userdata, uint32_t id, const struct spa_pod *param)
{
    struct fixture *f = userdata;
    if (!f->frames || id != SPA_PARAM_Format || !param)
        return;
    struct spa_video_info_raw info = {0};
    if (spa_format_video_raw_parse(param, &info) < 0 ||
            info.format != f->pixel_format || info.size.width != 320 || info.size.height != 240) {
        f->failed = 1;
        pw_main_loop_quit(f->loop);
        return;
    }
    uint8_t bytes[512];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(bytes, sizeof(bytes));
    const struct spa_pod *params[] = {
        spa_pod_builder_add_object(&b, SPA_TYPE_OBJECT_ParamBuffers, SPA_PARAM_Buffers,
            SPA_PARAM_BUFFERS_buffers, SPA_POD_CHOICE_RANGE_Int(4, 2, 8),
            SPA_PARAM_BUFFERS_blocks, SPA_POD_Int(1),
            SPA_PARAM_BUFFERS_size, SPA_POD_Int(f->stride * 240 + f->offset),
            SPA_PARAM_BUFFERS_stride, SPA_POD_Int(f->stride),
            SPA_PARAM_BUFFERS_dataType, SPA_POD_CHOICE_FLAGS_Int(
                (1u << SPA_DATA_MemFd) | (1u << SPA_DATA_MemPtr))),
        f->timestamp_mode ? spa_pod_builder_add_object(&b, SPA_TYPE_OBJECT_ParamMeta, SPA_PARAM_Meta,
            SPA_PARAM_META_type, SPA_POD_Id(SPA_META_Header),
            SPA_PARAM_META_size, SPA_POD_Int(sizeof(struct spa_meta_header))) : NULL
    };
    f->format_ok = params[0] && (!f->timestamp_mode || params[1]) &&
        pw_stream_update_params(f->stream, params, f->timestamp_mode ? 2 : 1) >= 0;
    if (!f->format_ok) {
        f->failed = 1;
        pw_main_loop_quit(f->loop);
    }
}

static void process(void *userdata)
{
    struct fixture *f = userdata;
    if (!f->frames || !f->format_ok)
        return;
    struct pw_buffer *b = pw_stream_dequeue_buffer(f->stream);
    if (!b)
        return;
    struct spa_buffer *buf = b->buffer;
    if (!buf || buf->n_datas != 1 || !buf->datas[0].data ||
            !buf->datas[0].chunk || buf->datas[0].maxsize < f->stride * 240 + f->offset) {
        f->failed = 1;
        pw_main_loop_quit(f->loop);
    } else {
        struct spa_data *d = &buf->datas[0];
        memset(d->data, 0xA5, f->stride * 240 + f->offset);
        uint8_t *pixels = (uint8_t *)d->data + f->offset;
        for (unsigned y=0; y<240; ++y)
            for (unsigned x=0; x<320; ++x) {
                size_t i = (size_t)y*f->stride + x*4;
                int bgr = f->pixel_format == SPA_VIDEO_FORMAT_BGRx;
                pixels[i+(bgr ? 2 : 0)] = (uint8_t)(x + f->phase);
                pixels[i+1] = (uint8_t)y;
                pixels[i+(bgr ? 0 : 2)] = (uint8_t)(x^y);
                pixels[i+3] = 0xff;
            }
        /* For invalid offset injection advertise a different start without writing out of bounds. */
        d->chunk->offset = f->offset + (f->bad_offset ? 4u : 0u);
        d->chunk->size = f->stride * 240 - ((f->bad_chunk || (f->later_fault && f->phase >= 2u)) ? 4 : 0);
        d->chunk->stride = f->bad_stride ? -(int32_t)f->stride : (int32_t)f->stride;
        d->chunk->flags = 0;
        if (f->timestamp_mode) {
            struct spa_meta_header *h = spa_buffer_find_meta_data(buf, SPA_META_Header, sizeof(*h));
            struct timespec t;
            if (!h || clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
                f->failed = 1;
                pw_main_loop_quit(f->loop);
            } else {
                int64_t pts = (int64_t)t.tv_sec * INT64_C(1000000000) + t.tv_nsec;
                memset(h, 0, sizeof(*h));
                h->seq = ++f->sequence;
                h->pts = pts;
                if (f->timestamp_mode == 2)
                    h->pts = pts - INT64_C(3000000000);
                else if (f->timestamp_mode == 3)
                    h->pts = pts + INT64_C(3000000000);
                else if (f->timestamp_mode == 4)
                    h->seq = 1;
                else if (f->timestamp_mode == 5 && f->previous_pts)
                    h->pts = f->previous_pts;
                else if (f->timestamp_mode == 6)
                    h->flags = SPA_META_HEADER_FLAG_CORRUPTED;
                f->previous_pts = h->pts;
            }
        }
        if (f->changing)
            f->phase = f->later_fault && f->phase >= 2u ? 2u : (f->phase + 1u) % 16u;
    }
    if (pw_stream_queue_buffer(f->stream, b) < 0) {
        f->failed = 1;
        pw_main_loop_quit(f->loop);
    }
}

static int timestamp_mode(const char *arg)
{
    const char *modes[] = {"--frames-fresh", "--frames-stale", "--frames-future",
        "--frames-repeat-seq", "--frames-repeat-pts", "--frames-bad-header"};
    for (unsigned i = 0; i < sizeof(modes)/sizeof(modes[0]); i++)
        if (!strcmp(arg, modes[i]))
            return (int)i + 1;
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 1 && (argc != 2 || (strcmp(argv[1], "--frames") && strcmp(argv[1], "--frames-bgrx") && strcmp(argv[1], "--frames-padded") && strcmp(argv[1], "--frames-short") && strcmp(argv[1], "--frames-offset") && strcmp(argv[1], "--frames-bad-offset") && strcmp(argv[1], "--frames-bad-stride") && strcmp(argv[1], "--frames-changing") && strcmp(argv[1], "--frames-changing-fault") && !timestamp_mode(argv[1]))))
        return 2;
    struct fixture f = { .frames = argc == 2,
        .pixel_format = argc == 2 && !strcmp(argv[1], "--frames-bgrx")
            ? SPA_VIDEO_FORMAT_BGRx : SPA_VIDEO_FORMAT_RGBx,
        .stride = argc == 2 && (!strcmp(argv[1], "--frames-padded") || !strcmp(argv[1], "--frames-short")) ? 320*4+64 : 320*4,
        .bad_chunk = argc == 2 && !strcmp(argv[1], "--frames-short"),
        .offset = argc == 2 && (!strcmp(argv[1], "--frames-offset") || !strcmp(argv[1], "--frames-bad-offset") || !strcmp(argv[1], "--frames-bad-stride")) ? 64u : 0u,
        .bad_offset = argc == 2 && !strcmp(argv[1], "--frames-bad-offset"),
        .bad_stride = argc == 2 && !strcmp(argv[1], "--frames-bad-stride"),
        .changing = argc == 2 && (!strcmp(argv[1], "--frames-changing") || !strcmp(argv[1], "--frames-changing-fault")),
        .later_fault = argc == 2 && !strcmp(argv[1], "--frames-changing-fault"),
        .timestamp_mode = argc == 2 ? timestamp_mode(argv[1]) : 0 };
    if (f.timestamp_mode)
        f.changing = 1;
    static const struct pw_stream_events events = {
        PW_VERSION_STREAM_EVENTS, .state_changed = state_changed,
        .param_changed = format_changed, .process = process
    };
    pw_init(NULL, NULL);
    f.loop = pw_main_loop_new(NULL);
    if (!f.loop) {
        pw_deinit();
        return 1;
    }
    struct pw_stream *stream = pw_stream_new_simple(
        pw_main_loop_get_loop(f.loop), "cvplay-isolated-video",
        pw_properties_new(PW_KEY_NODE_NAME, "cvplay-isolated-video",
                          PW_KEY_MEDIA_CLASS, "Video/Source",
                          PW_KEY_MEDIA_TYPE, "Video",
                          PW_KEY_MEDIA_CATEGORY, "Capture", NULL),
        &events, &f);
    f.stream = stream;
    if (f.frames)
        f.timer = pw_loop_add_timer(pw_main_loop_get_loop(f.loop), tick, &f);
    int status = 1;
    if (stream && (!f.frames || f.timer)) {
        uint8_t buffer[1024];
        struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(buffer, sizeof(buffer));
        struct spa_rectangle size = SPA_RECTANGLE(320, 240);
        struct spa_fraction rate = SPA_FRACTION(10, 1);
        const struct spa_pod *params[] = {
            spa_pod_builder_add_object(&builder, SPA_TYPE_OBJECT_Format, SPA_PARAM_EnumFormat,
                SPA_FORMAT_mediaType, SPA_POD_Id(SPA_MEDIA_TYPE_video),
                SPA_FORMAT_mediaSubtype, SPA_POD_Id(SPA_MEDIA_SUBTYPE_raw),
                SPA_FORMAT_VIDEO_format, SPA_POD_Id(f.pixel_format),
                SPA_FORMAT_VIDEO_size, SPA_POD_Rectangle(&size),
                SPA_FORMAT_VIDEO_framerate, SPA_POD_Fraction(&rate))
        };
        if (pw_stream_connect(stream, PW_DIRECTION_OUTPUT, PW_ID_ANY,
                              PW_STREAM_FLAG_DRIVER | PW_STREAM_FLAG_MAP_BUFFERS, params, 1) >= 0)
            status = pw_main_loop_run(f.loop) < 0 || f.failed;
    }
    if (f.timer)
        pw_loop_destroy_source(pw_main_loop_get_loop(f.loop), f.timer);
    f.timer = NULL;
    if (stream)
        pw_stream_destroy(stream);
    pw_main_loop_destroy(f.loop);
    pw_deinit();
    return status;
}
