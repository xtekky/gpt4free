// Runs a compiled Python program (etc/web/build.py) in a page or worker.
import { Sockets } from "./sockets.mjs";

/**
 * @param createProgram default export of the program's .mjs
 * @param options.args  sys.argv[1:]
 * @param options.env   os.environ
 * @param options.fetch carries the program's HTTP requests; the page's own
 *   fetch() reaches other sites only where they allow it (CORS)
 * @returns {exited, serve}: a promise of the exit code; and, for a program
 *   that listens, serve(Request) -> Response
 */
export async function start(createProgram, { args = [], env = {}, print = console.log,
  printErr = console.warn, fetch: send = browserFetch } = {}) {
  const sockets = new Sockets({ fetch: send });
  // Without a request to serve, Sockets ignores timeouts, as an idle server
  // should. A program that does not listen needs them all the time.
  sockets.active++;
  sockets.listening.then(() => { sockets.active--; });
  let fail;
  const crashed = new Promise((_, reject) => { fail = reject; });
  const program = await createProgram({
    noInitialRun: true, sockets, print, printErr, onContextError: error => fail(error),
    preRun: [module => { Object.assign(module.ENV, { HOME: "/home/web_user" }, env); }]
  });
  const run = async () => {
    try {
      return await program.callMain(args);
    } catch (error) {
      if (error?.name === "ExitStatus") return error.status;
      throw error;
    }
  };
  const exited = Promise.race([run(), crashed]);
  exited.then(code => sockets.abort(new Error(`the program ended (${code})`)), error => sockets.abort(error));
  return {
    exited,
    async serve(request) {
      await Promise.race([sockets.listening, sockets.aborted]);
      return sockets.serve(request);
    }
  };
}

// A page cannot see redirects, so the browser has to follow them.
function browserFetch(url, init) {
  return fetch(url, { ...init, redirect: "follow" });
}
