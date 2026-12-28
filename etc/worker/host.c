/* What pyaot's generated C expects from the system and a Worker lacks:
   stack switching, sockets, sleeping and TLS. host.js does the work; an
   import marked async there suspends the calling wasm stack (JSPI). */
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#include <emscripten.h>
#include <emscripten/stack.h>

extern void _emscripten_stack_restore(void *stack);
extern void host_swap(ucontext_t *from, ucontext_t *to, int first);
extern void host_context_free(ucontext_t *ctx);
extern void host_overflow(void);
extern void host_sleep(double ms);
extern int host_socket(void);
extern int host_listen(int fd);
extern int host_accept(int fd, int nonblocking, double timeout_ms);
extern int host_connect(int fd, unsigned address, int port);
extern int host_tls(int fd);
extern int host_send(int fd, const void *data, int length);
extern int host_recv(int fd, void *data, int length, int nonblocking, double timeout_ms);
extern int host_poll(struct pollfd *fds, int count, double timeout_ms);
extern void host_close(int fd);
extern void host_shutdown(int fd);
extern unsigned host_resolve(const char *name);

/* ---- contexts. pyaot's own stack allocation is compiled down to a few
   bytes (PY_GEN_STACK_SIZE), so the size is decided here. uc_stack.ss_sp is
   that stub, uc_link the saved C stack pointer, uc_flags 1 until the first
   switch, uc_stack.ss_size the stack that belongs to the context and
   uc_stack.ss_flags GUARD for a context that has one. ---- */
#ifndef CONTEXT_STACK
#define CONTEXT_STACK (64 * 1024)
#endif
#define GUARD 0x5afe57ac

int getcontext(ucontext_t *ctx) { memset(ctx, 0, sizeof *ctx); return 0; }

static void (*context_entry)(void);
static void *spare[16];
static int spares;

void makecontext(ucontext_t *ctx, void (*entry)(void), int argc, ...) {
    (void)argc;
    context_entry = entry; /* pyaot has just this one */
    char *stack = spares ? spare[--spares] : malloc(CONTEXT_STACK);
    if (!stack) abort();
    *(unsigned *)stack = GUARD;
    ctx->uc_stack.ss_size = (size_t)stack;
    ctx->uc_link = (void *)(((uintptr_t)stack + CONTEXT_STACK) & ~15UL);
    ctx->uc_stack.ss_flags = GUARD;
    ctx->uc_flags = 1;
}

EMSCRIPTEN_KEEPALIVE void context_start(void) { context_entry(); }

static void check_stack(const ucontext_t *ctx) {
    const unsigned *stack = (const unsigned *)ctx->uc_stack.ss_size;
    if (stack && *stack != GUARD) host_overflow();
}
int swapcontext(ucontext_t *from, const ucontext_t *target) {
    ucontext_t *to = (ucontext_t *)target;
    void *mine = (void *)emscripten_stack_get_current();
    int first = to->uc_flags;
    /* An overflow has overwritten the heap below: end here, with the reason. */
    if (from->uc_stack.ss_flags == GUARD) check_stack(from);
    if (!to->uc_link) abort();
    to->uc_flags = 0;
    from->uc_flags = 0;
    from->uc_link = mine;
    _emscripten_stack_restore(to->uc_link);
    host_swap(from, to, first);
    _emscripten_stack_restore(mine);
    return 0;
}
void pyaot_context_free(ucontext_t *ctx) {
    void *stack = (void *)ctx->uc_stack.ss_size;
    check_stack(ctx);
    host_context_free(ctx);
    ctx->uc_stack.ss_size = 0;
    if (spares < 16) spare[spares++] = stack;
    else free(stack);
}

/* ---- time ---- */
int nanosleep(const struct timespec *wait, struct timespec *left) {
    if (left) memset(left, 0, sizeof *left);
    host_sleep(wait->tv_sec * 1000.0 + wait->tv_nsec / 1e6);
    return 0;
}
int usleep(unsigned us) { host_sleep(us / 1000.0); return 0; }
unsigned sleep(unsigned seconds) { host_sleep(seconds * 1000.0); return 0; }

/* ---- sockets: numbers from FIRST on, below are files ---- */
#define FIRST 1000
#define SOCKETS 4096
static struct { char nonblocking; double timeout; int port; } options[SOCKETS];
#define OPTION(fd) options[(fd) - FIRST]

static int result(int value) {
    if (value >= 0) return value;
    errno = -value;
    return -1;
}
static int opened(int fd) {
    if (fd >= FIRST + SOCKETS) { host_close(fd); errno = EMFILE; return -1; }
    if (fd >= 0) memset(&OPTION(fd), 0, sizeof options[0]);
    return result(fd);
}
int socket(int family, int type, int protocol) {
    (void)family; (void)protocol;
    if ((type & 15) != SOCK_STREAM) { errno = EPROTONOSUPPORT; return -1; }
    return opened(host_socket());
}
int bind(int fd, const struct sockaddr *address, socklen_t length) {
    (void)length;
    OPTION(fd).port = ntohs(((const struct sockaddr_in *)address)->sin_port);
    return 0;
}
int listen(int fd, int backlog) { (void)backlog; return result(host_listen(fd)); }

static void set_address(struct sockaddr *address, socklen_t *length, in_addr_t ip, int port) {
    struct sockaddr_in in = {0};
    in.sin_family = AF_INET;
    in.sin_addr.s_addr = htonl(ip);
    in.sin_port = htons(port);
    if (!address || !length) return;
    memcpy(address, &in, *length < sizeof in ? *length : sizeof in);
    *length = sizeof in;
}
// Clients are remote: g4f trusts loopback ones with its logs. The address is
// one reserved for documentation (192.0.2.1).
#define CLIENT 0xc0000201
int accept(int fd, struct sockaddr *address, socklen_t *length) {
    int c = opened(host_accept(fd, OPTION(fd).nonblocking, OPTION(fd).timeout));
    if (c >= 0) set_address(address, length, CLIENT, c);
    return c;
}
int connect(int fd, const struct sockaddr *address, socklen_t length) {
    (void)length;
    const struct sockaddr_in *in = (const struct sockaddr_in *)address;
    if (in->sin_family != AF_INET) { errno = EAFNOSUPPORT; return -1; }
    return result(host_connect(fd, ntohl(in->sin_addr.s_addr), ntohs(in->sin_port)));
}
ssize_t send(int fd, const void *data, size_t length, int flags) {
    (void)flags;
    return result(host_send(fd, data, (int)length));
}
ssize_t recv(int fd, void *data, size_t length, int flags) {
    (void)flags;
    return result(host_recv(fd, data, (int)length, OPTION(fd).nonblocking, OPTION(fd).timeout));
}
int poll(struct pollfd *fds, nfds_t count, int timeout) {
    return result(host_poll(fds, (int)count, timeout));
}
int shutdown(int fd, int how) { if (how != SHUT_RD) host_shutdown(fd); return 0; }
int getsockname(int fd, struct sockaddr *address, socklen_t *length) {
    set_address(address, length, INADDR_LOOPBACK, OPTION(fd).port);
    return 0;
}
int getpeername(int fd, struct sockaddr *address, socklen_t *length) {
    set_address(address, length, CLIENT, fd);
    return 0;
}
int getsockopt(int fd, int level, int option, void *value, socklen_t *length) {
    (void)fd; (void)level; (void)option;
    memset(value, 0, *length);
    return 0;
}
int setsockopt(int fd, int level, int option, const void *value, socklen_t length) {
    if (level == SOL_SOCKET && option == SO_RCVTIMEO && length >= sizeof(struct timeval)) {
        const struct timeval *t = value;
        OPTION(fd).timeout = t->tv_sec * 1000.0 + t->tv_usec / 1000.0;
    }
    return 0;
}
int gethostname(char *name, size_t length) { strncpy(name, "worker", length); return 0; }

int getaddrinfo(const char *host, const char *service, const struct addrinfo *hints,
                struct addrinfo **out) {
    (void)hints;
    struct { struct addrinfo info; struct sockaddr_in in; } *entry = calloc(1, sizeof *entry);
    if (!entry) return EAI_MEMORY;
    struct in_addr literal;
    entry->in.sin_family = AF_INET;
    entry->in.sin_port = htons(service ? atoi(service) : 0);
    entry->in.sin_addr.s_addr = host && inet_aton(host, &literal)
        ? literal.s_addr : htonl(host ? host_resolve(host) : INADDR_ANY);
    entry->info.ai_family = AF_INET;
    entry->info.ai_socktype = SOCK_STREAM;
    entry->info.ai_addrlen = sizeof entry->in;
    entry->info.ai_addr = (struct sockaddr *)&entry->in;
    *out = &entry->info;
    return 0;
}
void freeaddrinfo(struct addrinfo *info) { free(info); }

extern int __real_close(int fd);
int __wrap_close(int fd) {
    if (fd < FIRST) return __real_close(fd);
    host_close(fd);
    return 0;
}
extern int __real_fcntl(int fd, int command, ...);
int __wrap_fcntl(int fd, int command, ...) {
    va_list list;
    va_start(list, command);
    long argument = va_arg(list, long);
    va_end(list);
    if (fd < FIRST) return __real_fcntl(fd, command, argument);
    if (command == F_SETFL) OPTION(fd).nonblocking = (argument & O_NONBLOCK) != 0;
    if (command == F_GETFL) return OPTION(fd).nonblocking ? O_RDWR | O_NONBLOCK : O_RDWR;
    return 0;
}

/* ---- TLS: pyaot loads OpenSSL by name. The connection is only marked as
   https here; fetch() encrypts and checks certificates. ---- */
typedef struct { int fd, last; } Tls;
static int tls_context;
static void *tls_method(void) { return &tls_context; }
static void *tls_ctx_new(const void *method) { (void)method; return &tls_context; }
static void tls_ctx_free(void *ctx) { (void)ctx; }
static int tls_default_paths(void *ctx) { (void)ctx; return 1; }
static int tls_load_paths(void *ctx, const char *file, const char *path) {
    (void)ctx; (void)file; (void)path; return 1;
}
static void tls_verify(void *ctx, int mode, void *callback) { (void)ctx; (void)mode; (void)callback; }
static long tls_ctrl(void *ctx, int command, long number, void *data) {
    (void)ctx; (void)command; (void)number; (void)data; return 1;
}
static void *tls_new(void *ctx) { (void)ctx; return calloc(1, sizeof(Tls)); }
static void tls_free(void *ssl) { free(ssl); }
static int tls_set_fd(void *ssl, int fd) { ((Tls *)ssl)->fd = fd; return 1; }
static int tls_connect(void *ssl) { return host_tls(((Tls *)ssl)->fd) == 0; }
static int tls_read(void *ssl, void *data, int length) {
    return ((Tls *)ssl)->last = (int)recv(((Tls *)ssl)->fd, data, (size_t)length, 0);
}
static int tls_write(void *ssl, const void *data, int length) {
    return ((Tls *)ssl)->last = (int)send(((Tls *)ssl)->fd, data, (size_t)length, 0);
}
static int tls_shutdown(void *ssl) { (void)ssl; return 1; }
static int tls_error(const void *ssl, int returned) {
    (void)ssl;
    if (returned == 0) return 6; /* SSL_ERROR_ZERO_RETURN */
    return errno == EAGAIN ? 2 : 5; /* WANT_READ, SYSCALL */
}
static long tls_verified(const void *ssl) { (void)ssl; return 0; }
static const char *tls_version(const void *ssl) { (void)ssl; return "TLSv1.3"; }
static const char *tls_library(int kind) { (void)kind; return "OpenSSL 3.0.0 (fetch)"; }

void *dlopen(const char *name, int flags) {
    (void)flags;
    return name && !strcmp(name, "libssl.so.3") ? &tls_context : NULL;
}
int dlclose(void *handle) { (void)handle; return 0; }
void *dlsym(void *restrict handle, const char *restrict name) {
    static const struct { const char *name; void *function; } table[] = {
        {"TLS_method", tls_method}, {"TLS_client_method", tls_method},
        {"SSL_CTX_new", tls_ctx_new}, {"SSL_CTX_free", tls_ctx_free},
        {"SSL_CTX_set_default_verify_paths", tls_default_paths},
        {"SSL_CTX_load_verify_locations", tls_load_paths},
        {"SSL_CTX_set_verify", tls_verify}, {"SSL_CTX_ctrl", tls_ctrl},
        {"SSL_new", tls_new}, {"SSL_free", tls_free}, {"SSL_set_fd", tls_set_fd},
        {"SSL_ctrl", tls_ctrl}, {"SSL_connect", tls_connect}, {"SSL_accept", tls_connect},
        {"SSL_read", tls_read}, {"SSL_write", tls_write},
        {"SSL_shutdown", tls_shutdown}, {"SSL_get_error", tls_error},
        {"SSL_get_verify_result", tls_verified}, {"SSL_get_version", tls_version},
        {"OpenSSL_version", tls_library}};
    if (handle)
        for (size_t i = 0; i < sizeof table / sizeof *table; i++)
            if (!strcmp(table[i].name, name)) return table[i].function;
    return NULL;
}
