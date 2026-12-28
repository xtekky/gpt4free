// g4f's API server, compiled from Python to WebAssembly, as a Worker. One
// Durable Object runs it: requests share the server's memory and event loop,
// which plain Worker isolates do not allow.
import { DurableObject } from "cloudflare:workers";
import module from "./g4f.wasm";
import createProgram from "./g4f.mjs";
import { Sockets } from "./sockets.mjs";

// Generated C keeps most of what it allocates: start afresh above this
// (a Durable Object has 128 MB), as soon as no request is being served.
const MEMORY_LIMIT = 80 * 1024 * 1024;

export class Server extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.env = env;
  }

  start() {
    const sockets = new Sockets();
    const server = { sockets, failed: null };
    const stop = error => {
      if (server.failed) return;
      server.failed = error instanceof Error ? error : new Error(`the server ended (${error})`);
      console.error("server stopped:", server.failed.stack || server.failed);
      sockets.abort(server.failed);
      if (this.server === server) this.server = null;
    };
    server.ready = createProgram({
      noInitialRun: true,
      sockets,
      onContextError: stop,
      print: text => console.log(text),
      printErr: text => console.log(text),
      preRun: [program => {
        for (const [key, value] of Object.entries(this.env)) {
          if (typeof value === "string") program.ENV[key] = value;
        }
        program.ENV.HOME = "/home/web_user";
      }],
      instantiateWasm(imports, done) {
        done(new WebAssembly.Instance(module, imports), module);
        return {};
      }
    }).then(program => {
      server.program = program;
      Promise.resolve(program.callMain([])).then(stop, stop);
      return Promise.race([sockets.listening, sockets.aborted]);
    });
    return server;
  }

  async fetch(request) {
    if (this.server && !this.server.sockets.active
      && this.server.program?.HEAPU8.length > MEMORY_LIMIT) this.server = null;
    const server = this.server ??= this.start();
    try {
      await server.ready;
      return await server.sockets.serve(request);
    } catch (error) {
      return Response.json({ error: { message: `Server error: ${error.message}` } }, { status: 503 });
    }
  }
}

export default {
  fetch(request, env) {
    // A Worker is reachable by everyone: serve without a key only on request.
    if (!env.G4F_API_KEY && env.G4F_PUBLIC !== "true") {
      return Response.json({ error: { message:
        "Set the secret G4F_API_KEY, or G4F_PUBLIC to \"true\" to serve everyone" } }, { status: 503 });
    }
    return env.SERVER.get(env.SERVER.idFromName("global")).fetch(request);
  }
};
