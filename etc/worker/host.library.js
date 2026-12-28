// Emscripten library: hands the imports of host.c to the Sockets object the
// caller passes as Module.sockets (see sockets.mjs).
addToLibrary({
  $contexts: "new Map()",
  host_swap__deps: ["$contexts"],
  host_swap__async: true,
  host_swap: (from, to, first) => new Promise((resolve, reject) => {
    contexts.set(from, resolve);
    if (first) {
      _context_start().catch(error => Module.onContextError(error));
    } else {
      const resume = contexts.get(to);
      contexts.delete(to);
      resume();
    }
  }),
  host_context_free__deps: ["$contexts"],
  host_context_free: ctx => { contexts.delete(ctx); },
  host_overflow: () => { throw new Error("stack overflow in a coroutine"); },
  host_sleep__async: true,
  host_sleep: ms => new Promise(resolve => setTimeout(resolve, ms)),
  host_socket: () => Module.sockets.socket(),
  host_listen: fd => Module.sockets.listen(fd),
  host_accept__async: true,
  host_accept: (fd, nonblocking, timeout) => Module.sockets.accept(fd, nonblocking, timeout),
  host_connect: (fd, address, port) => Module.sockets.connect(fd, address >>> 0, port),
  host_tls: fd => Module.sockets.tls(fd),
  host_send: (fd, data, length) => Module.sockets.send(fd, HEAPU8.slice(data, data + length)),
  host_recv__async: true,
  host_recv: async (fd, data, length, nonblocking, timeout) => {
    const bytes = await Module.sockets.recv(fd, length, nonblocking, timeout);
    if (typeof bytes === "number") return bytes;
    HEAPU8.set(bytes, data);
    return bytes.length;
  },
  host_poll__async: true,
  host_poll: async (fds, count, timeout) => {
    const read = i => [HEAP32[(fds + 8 * i) >> 2], HEAP16[(fds + 8 * i + 4) >> 1]];
    const events = await Module.sockets.poll(Array.from({ length: count }, (_, i) => read(i)), timeout);
    events.forEach((event, i) => { HEAP16[(fds + 8 * i + 6) >> 1] = event; });
    return events.filter(Boolean).length;
  },
  host_close: fd => Module.sockets.close(fd),
  host_shutdown: fd => Module.sockets.shutdown(fd),
  host_resolve: name => Module.sockets.resolve(UTF8ToString(name))
});
