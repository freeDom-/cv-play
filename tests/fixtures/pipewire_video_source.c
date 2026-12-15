/* Test-only node. Runs on the isolated daemon selected by the test.
 * It advertises a fixed raw-video format, but produces no frames.
 */
#include <pipewire/pipewire.h>
#include <spa/param/video/format-utils.h>
#include <spa/pod/builder.h>
#include <stdint.h>
#include <stdio.h>

struct fixture {
    struct pw_main_loop *loop;
    int failed;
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
}

int main(void)
{
    struct fixture f = {0};
    static const struct pw_stream_events events = {
        PW_VERSION_STREAM_EVENTS, .state_changed = state_changed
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
    int status = 1;
    if (stream) {
        uint8_t buffer[1024];
        struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(buffer, sizeof(buffer));
        struct spa_rectangle size = SPA_RECTANGLE(320, 240);
        struct spa_fraction rate = SPA_FRACTION(10, 1);
        const struct spa_pod *params[] = {
            spa_pod_builder_add_object(&builder, SPA_TYPE_OBJECT_Format, SPA_PARAM_EnumFormat,
                SPA_FORMAT_mediaType, SPA_POD_Id(SPA_MEDIA_TYPE_video),
                SPA_FORMAT_mediaSubtype, SPA_POD_Id(SPA_MEDIA_SUBTYPE_raw),
                SPA_FORMAT_VIDEO_format, SPA_POD_Id(SPA_VIDEO_FORMAT_RGBx),
                SPA_FORMAT_VIDEO_size, SPA_POD_Rectangle(&size),
                SPA_FORMAT_VIDEO_framerate, SPA_POD_Fraction(&rate))
        };
        if (pw_stream_connect(stream, PW_DIRECTION_OUTPUT, PW_ID_ANY,
                              PW_STREAM_FLAG_DRIVER, params, 1) >= 0)
            status = pw_main_loop_run(f.loop) < 0 || f.failed;
        pw_stream_destroy(stream);
    }
    pw_main_loop_destroy(f.loop);
    pw_deinit();
    return status;
}
