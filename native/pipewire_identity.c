/* Experimental, one-shot registry probe. No stream creation or frame access.
 * The caller supplies an already-connected socket and the expected identity.
 * No connection by name, node selection by name, or fallback.
 */
#include <pipewire/pipewire.h>
#include <pipewire/permission.h>
#include <errno.h>
#include <stdint.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct probe {
    struct pw_main_loop *loop;
    uint32_t node;
    uint64_t serial;
    int seq;
    int matched, invalid, synced;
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
    if (id == p->node)
        p->invalid = 1;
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

int main(int argc, char **argv)
{
    uint64_t fd, node, serial;
    if (argc != 4 || !parse_uint(argv[1], INT_MAX, &fd) || fd < 3 ||
        !parse_uint(argv[2], UINT32_MAX-1, &node) || !node ||
        !parse_uint(argv[3], UINT64_MAX, &serial) || !serial)
        return 2;
    struct probe p = { .node = (uint32_t)node, .serial = serial };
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
        result = 0;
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
    if (result == 0)
        puts("verified");
    return result;
}
