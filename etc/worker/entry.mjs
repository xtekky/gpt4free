// g4f's API server, compiled from Python to WebAssembly, as a Worker. One
// Durable Object runs it: requests share the server's memory and event loop,
// which plain Worker isolates do not allow.
import { DurableObject } from "cloudflare:workers";
import module from "./g4f.wasm";
import createProgram from "./g4f.mjs";
import { Sockets } from "./sockets.mjs";

// A Durable Object has 128 MB. Generated C keeps most of what it allocates, so
// the server starts afresh above RESTART_AT, once the running requests are done.
// Each of those needs 2 to 3 MB: the others wait.
const MB = 1024 * 1024;
const RESTART_AT = 80 * MB;
const FULL_AT = 105 * MB;
const MAX_RUNNING = 8; // without those that send nothing for a while
const DRAIN_MS = 20000; // a long answer must not hold up the others for longer
const RETRY_MS = 60000; // until the next attempt after that
const WAIT_MS = 45000; // for a free place, then the answer is 503

export class Server extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.env = env;
    this.running = 0;
    this.places = 0; // taken, of MAX_RUNNING
    this.waiting = []; // called when a request is done
    this.drainAfter = 0;
  }

  get memory() { return this.server?.program?.HEAPU8.length ?? 0; }

  /** Resolves when a request is done, or at the given time. */
  done(until) {
    return new Promise(resolve => {
      const timer = setTimeout(resolve, Math.max(0, until - Date.now()));
      this.waiting.push(() => { clearTimeout(timer); resolve(); });
    });
  }

  /** Restart once the running requests are done. If memory runs out, do not
      wait for those that send nothing: they may never end. */
  async drain() {
    const until = Date.now() + DRAIN_MS;
    const full = () => this.memory >= FULL_AT;
    while ((full() ? this.places : this.running) && Date.now() < until) await this.done(until);
    if (this.running && !full()) {
      this.drainAfter = Date.now() + RETRY_MS;
      return;
    }
    if (!this.server) return;
    console.log("restarting to free memory");
    this.server.sockets.abort(new Error("restarted to free memory"));
    this.server.sockets.stop();
    this.server.program = null;
    this.server = null;
    // Freed only by a garbage collection: give it a chance to run first.
    await new Promise(resolve => setTimeout(resolve, 0));
  }

  /** Wait until the server can take one more request, and count it at once:
      all who wait wake up together. False if that takes too long. */
  async admit() {
    const until = Date.now() + WAIT_MS;
    for (;;) {
      if (this.draining) await this.draining;
      else if (this.memory >= FULL_AT || (this.memory > RESTART_AT && Date.now() >= this.drainAfter)) {
        this.draining = this.drain().finally(() => { this.draining = null; });
      } else if (this.places >= MAX_RUNNING) {
        if (Date.now() >= until) return false;
        await this.done(until);
      }
      else {
        this.running++;
        this.places++;
        return true;
      }
    }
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
    if (!await this.admit()) {
      return Response.json({ error: { message: "The server is busy, try again later" } },
        { status: 503, headers: { "retry-after": "20" } });
    }
    const server = this.server ??= this.start();
    let place = true, counted = true;
    const leave = () => {
      if (place) this.places--;
      place = false;
      for (const go of this.waiting.splice(0)) go();
    };
    const done = () => {
      if (counted) this.running--;
      counted = false;
      leave();
    };
    try {
      await server.ready;
      return await server.sockets.serve(request, done, leave);
    } catch (error) {
      done();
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
