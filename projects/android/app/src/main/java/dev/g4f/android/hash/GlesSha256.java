package dev.g4f.android.hash;

import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLSurface;
import android.opengl.GLES20;
import android.opengl.GLES30;
import android.opengl.GLES31;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.IntBuffer;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Cake hashing on the GPU through an OpenGL ES 3.1 compute shader: the
 * native counterpart of the cake baker's WebGPU shader, for WebViews without
 * WebGPU. Nearly every Android GPU supports ES 3.1, WebGPU only some.
 *
 * <p>All GL calls run on one thread that owns an offscreen EGL context.
 * {@link #open()} compiles the shader and checks it against the CPU before
 * the GPU is used; results are verified again by the caller.
 */
public final class GlesSha256 {
    /** Highest nonce the shader handles (u32). */
    public static final long MAX_NONCE = 0xffffffffL;
    private static final int MAX_FOUND = 16;
    private static final int FOUND_BYTES = (1 + MAX_FOUND + MAX_FOUND * 8) * 4;
    private static final int MAX_MESSAGE_BYTES = 128;
    private static final int GL_EGL_OPENGL_ES3_BIT = 0x40;

    static final String SHADER = "#version 310 es\n"
            + "precision highp int;\n"
            + "layout(local_size_x = 64) in;\n"
            + "layout(std430, binding = 0) readonly buffer PrefixBuf { uint prefixWords[]; };\n"
            + "layout(std430, binding = 1) buffer FoundBuf {\n"
            + "  uint foundCount; uint foundNonces[16]; uint foundHashes[128];\n"
            + "};\n"
            + "layout(location = 0) uniform uint u_prefix_len;\n"
            + "layout(location = 1) uniform uint u_nonce_start;\n"
            + "layout(location = 2) uniform uint u_num_hashes;\n"
            + "layout(location = 3) uniform uint u_digits;\n"
            + "layout(location = 4) uniform uint u_num_blocks;\n"
            + "layout(location = 5) uniform uint u_difficulty;\n"
            + "const uint K[64] = uint[64](\n"
            + "  0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,\n"
            + "  0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,\n"
            + "  0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,\n"
            + "  0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,\n"
            + "  0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,\n"
            + "  0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,\n"
            + "  0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,\n"
            + "  0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,\n"
            + "  0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,\n"
            + "  0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,\n"
            + "  0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u);\n"
            + "uint msg[32];\n"
            + "uint H[8];\n"
            + "uint rotr(uint x, uint n) { return (x >> n) | (x << (32u - n)); }\n"
            + "void setByte(uint i, uint v) {\n"
            + "  uint shift = (3u - (i & 3u)) * 8u;\n"
            + "  msg[i >> 2u] = (msg[i >> 2u] & ~(0xffu << shift)) | ((v & 0xffu) << shift);\n"
            + "}\n"
            + "void compress(uint offset) {\n"
            + "  uint w[16];\n"
            + "  for (uint i = 0u; i < 16u; i++) w[i] = msg[offset + i];\n"
            + "  uint a = H[0]; uint b = H[1]; uint c = H[2]; uint d = H[3];\n"
            + "  uint e = H[4]; uint f = H[5]; uint g = H[6]; uint h = H[7];\n"
            + "  for (uint i = 0u; i < 64u; i++) {\n"
            + "    uint wi;\n"
            + "    if (i < 16u) {\n"
            + "      wi = w[i];\n"
            + "    } else {\n"
            + "      uint w15 = w[(i + 1u) & 15u];\n"
            + "      uint w2 = w[(i + 14u) & 15u];\n"
            + "      uint s0 = rotr(w15, 7u) ^ rotr(w15, 18u) ^ (w15 >> 3u);\n"
            + "      uint s1 = rotr(w2, 17u) ^ rotr(w2, 19u) ^ (w2 >> 10u);\n"
            + "      wi = w[i & 15u] + s0 + w[(i + 9u) & 15u] + s1;\n"
            + "      w[i & 15u] = wi;\n"
            + "    }\n"
            + "    uint S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);\n"
            + "    uint ch = (e & f) ^ ((~e) & g);\n"
            + "    uint t1 = h + S1 + ch + K[i] + wi;\n"
            + "    uint S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);\n"
            + "    uint maj = (a & b) ^ (a & c) ^ (b & c);\n"
            + "    uint t2 = S0 + maj;\n"
            + "    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;\n"
            + "  }\n"
            + "  H[0] += a; H[1] += b; H[2] += c; H[3] += d;\n"
            + "  H[4] += e; H[5] += f; H[6] += g; H[7] += h;\n"
            + "}\n"
            + "void main() {\n"
            + "  uint idx = gl_GlobalInvocationID.x;\n"
            + "  if (idx >= u_num_hashes) return;\n"
            + "  uint nonce = u_nonce_start + idx;\n"
            + "  for (uint i = 0u; i < 32u; i++) msg[i] = 0u;\n"
            // The prefix buffer is zero-padded to whole words.
            + "  uint prefixWordCount = (u_prefix_len + 3u) >> 2u;\n"
            + "  for (uint i = 0u; i < prefixWordCount; i++) msg[i] = prefixWords[i];\n"
            + "  uint total = u_prefix_len + u_digits;\n"
            + "  uint tmp = nonce;\n"
            + "  for (uint i = 0u; i < u_digits; i++) {\n"
            + "    setByte(total - 1u - i, 0x30u + (tmp % 10u));\n"
            + "    tmp = tmp / 10u;\n"
            + "  }\n"
            + "  setByte(total, 0x80u);\n"
            + "  uint paddedLen = u_num_blocks * 64u;\n"
            + "  uint bitLen = total * 8u;\n"
            + "  for (uint i = 0u; i < 4u; i++) setByte(paddedLen - 1u - i, (bitLen >> (8u * i)) & 0xffu);\n"
            + "  H[0] = 0x6a09e667u; H[1] = 0xbb67ae85u; H[2] = 0x3c6ef372u; H[3] = 0xa54ff53au;\n"
            + "  H[4] = 0x510e527fu; H[5] = 0x9b05688cu; H[6] = 0x1f83d9abu; H[7] = 0x5be0cd19u;\n"
            + "  for (uint blk = 0u; blk < u_num_blocks; blk++) compress(blk * 16u);\n"
            + "  uint zeros = 0u;\n"
            + "  for (uint i = 0u; i < 8u; i++) {\n"
            + "    if (H[i] == 0u) { zeros += 32u; continue; }\n"
            + "    zeros += uint(31 - findMSB(H[i]));\n"
            + "    break;\n"
            + "  }\n"
            + "  if (zeros >= u_difficulty) {\n"
            + "    uint pos = atomicAdd(foundCount, 1u);\n"
            + "    if (pos < 16u) {\n"
            + "      foundNonces[pos] = nonce;\n"
            + "      for (uint i = 0u; i < 8u; i++) foundHashes[pos * 8u + i] = H[i];\n"
            + "    }\n"
            + "  }\n"
            + "}\n";

    private final ExecutorService glThread = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "g4f-gles-sha256");
        thread.setDaemon(true);
        return thread;
    });

    private EGLDisplay display = EGL14.EGL_NO_DISPLAY;
    private EGLContext context = EGL14.EGL_NO_CONTEXT;
    private EGLSurface surface = EGL14.EGL_NO_SURFACE;
    private int program;
    private int prefixBuffer;
    private int foundBuffer;
    private int uPrefixLen, uNonceStart, uNumHashes, uDigits, uNumBlocks, uDifficulty;
    private String renderer = "";
    private String uploadedPrefix;

    /** One result of a GPU batch. */
    public static final class Hit {
        public final long nonce;
        public final String hash;

        Hit(long nonce, String hash) {
            this.nonce = nonce;
            this.hash = hash;
        }
    }

    /** Creates the context, compiles the shader and runs the self-test. */
    public void open() throws Exception {
        call(() -> {
            openOnGlThread();
            selfTest();
            return null;
        });
    }

    public String renderer() {
        return renderer;
    }

    /**
     * Hashes nonces [start, start + count), which must all have the same
     * number of digits and fit in u32. Returns up to 16 nonces that meet the
     * difficulty, in no particular order.
     */
    public Hit[] search(String prefix, long start, int count, int difficulty) throws Exception {
        return call(() -> dispatch(prefix, start, count, difficulty));
    }

    public void close() {
        try {
            call(() -> {
                if (program != 0) GLES20.glDeleteProgram(program);
                if (prefixBuffer != 0 || foundBuffer != 0) {
                    GLES20.glDeleteBuffers(2, new int[] {prefixBuffer, foundBuffer}, 0);
                }
                if (display != EGL14.EGL_NO_DISPLAY) {
                    EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE,
                            EGL14.EGL_NO_CONTEXT);
                    if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface);
                    if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context);
                    EGL14.eglTerminate(display);
                }
                display = EGL14.EGL_NO_DISPLAY;
                return null;
            });
        } catch (Exception ignored) {
            // Closing is best effort.
        } finally {
            glThread.shutdownNow();
        }
    }

    private <T> T call(Callable<T> task) throws Exception {
        try {
            return glThread.submit(task).get();
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof Exception) throw (Exception) cause;
            throw new Exception(cause);
        }
    }

    private void openOnGlThread() {
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        int[] version = new int[2];
        if (display == EGL14.EGL_NO_DISPLAY || !EGL14.eglInitialize(display, version, 0, version, 1)) {
            throw new IllegalStateException("no EGL display");
        }
        int[] configAttribs = {
                EGL14.EGL_RENDERABLE_TYPE, GL_EGL_OPENGL_ES3_BIT,
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_NONE,
        };
        EGLConfig[] configs = new EGLConfig[1];
        int[] count = new int[1];
        if (!EGL14.eglChooseConfig(display, configAttribs, 0, configs, 0, 1, count, 0) || count[0] == 0) {
            throw new IllegalStateException("no OpenGL ES 3 config");
        }
        context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT,
                new int[] {EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
        if (context == EGL14.EGL_NO_CONTEXT) throw new IllegalStateException("no OpenGL ES 3 context");
        surface = EGL14.eglCreatePbufferSurface(display, configs[0],
                new int[] {EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
        if (surface == EGL14.EGL_NO_SURFACE || !EGL14.eglMakeCurrent(display, surface, surface, context)) {
            throw new IllegalStateException("cannot bind the OpenGL ES context");
        }
        int[] major = new int[1];
        int[] minor = new int[1];
        GLES30.glGetIntegerv(GLES30.GL_MAJOR_VERSION, major, 0);
        GLES30.glGetIntegerv(GLES30.GL_MINOR_VERSION, minor, 0);
        if (major[0] < 3 || (major[0] == 3 && minor[0] < 1)) {
            throw new IllegalStateException("OpenGL ES " + major[0] + "." + minor[0]
                    + " has no compute shaders (3.1 needed)");
        }
        renderer = String.valueOf(GLES20.glGetString(GLES20.GL_RENDERER));

        int shader = GLES20.glCreateShader(GLES31.GL_COMPUTE_SHADER);
        GLES20.glShaderSource(shader, SHADER);
        GLES20.glCompileShader(shader);
        int[] status = new int[1];
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0);
        if (status[0] == 0) {
            String log = GLES20.glGetShaderInfoLog(shader);
            GLES20.glDeleteShader(shader);
            throw new IllegalStateException("compute shader: " + log);
        }
        program = GLES20.glCreateProgram();
        GLES20.glAttachShader(program, shader);
        GLES20.glLinkProgram(program);
        GLES20.glDeleteShader(shader);
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, status, 0);
        if (status[0] == 0) {
            throw new IllegalStateException("compute program: " + GLES20.glGetProgramInfoLog(program));
        }
        GLES20.glUseProgram(program);
        uPrefixLen = GLES20.glGetUniformLocation(program, "u_prefix_len");
        uNonceStart = GLES20.glGetUniformLocation(program, "u_nonce_start");
        uNumHashes = GLES20.glGetUniformLocation(program, "u_num_hashes");
        uDigits = GLES20.glGetUniformLocation(program, "u_digits");
        uNumBlocks = GLES20.glGetUniformLocation(program, "u_num_blocks");
        uDifficulty = GLES20.glGetUniformLocation(program, "u_difficulty");

        int[] buffers = new int[2];
        GLES20.glGenBuffers(2, buffers, 0);
        prefixBuffer = buffers[0];
        foundBuffer = buffers[1];
        GLES20.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, foundBuffer);
        GLES20.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, FOUND_BYTES, null, GLES20.GL_DYNAMIC_DRAW);
        GLES30.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, foundBuffer);
    }

    /** Difficulty 0 accepts every nonce: compare GPU digests with Java's,
     *  for a one-block and a two-block message and several digit counts. */
    private void selfTest() {
        String[] prefixes = {
                CakeHash.prefix("0f3c8a52-6d1e-4b7a-9c2f-5e8d1a4b7c90", "s"),
                CakeHash.prefix("0f3c8a52-6d1e-4b7a-9c2f-5e8d1a4b7c90", "salt-with-24-characters"),
        };
        long[] starts = {0, 95, 99990};
        for (String prefix : prefixes) {
            for (long start : starts) {
                int count = (int) Math.min(8, CakeHash.nextDigitBoundary(start) - start);
                Hit[] hits = dispatch(prefix, start, count, 0);
                if (hits.length != count) {
                    throw new IllegalStateException("GPU self-test returned " + hits.length + "/" + count);
                }
                for (Hit hit : hits) {
                    String expected = CakeHash.hex(CakeHash.digest(prefix, hit.nonce));
                    if (!expected.equals(hit.hash)) {
                        throw new IllegalStateException("GPU self-test digest mismatch at nonce " + hit.nonce);
                    }
                }
            }
        }
        uploadedPrefix = null;
    }

    private Hit[] dispatch(String prefix, long start, int count, int difficulty) {
        if (count <= 0) return new Hit[0];
        int digits = CakeHash.digits(start);
        if (start + count > CakeHash.nextDigitBoundary(start) || start + count - 1 > MAX_NONCE) {
            throw new IllegalArgumentException("nonce range must keep its digit count and fit in u32");
        }
        byte[] prefixBytes = prefix.getBytes(StandardCharsets.UTF_8);
        int total = prefixBytes.length + digits;
        if (total + 9 > MAX_MESSAGE_BYTES) {
            throw new IllegalArgumentException("message too long for the GPU shader");
        }
        int blocks = (total + 9 + 63) / 64;

        if (!prefix.equals(uploadedPrefix)) {
            int words = (prefixBytes.length + 3) / 4;
            int[] packed = new int[Math.max(words, 1)];
            for (int i = 0; i < prefixBytes.length; i++) {
                packed[i >> 2] |= (prefixBytes[i] & 0xff) << ((3 - (i & 3)) * 8);
            }
            IntBuffer data = ByteBuffer.allocateDirect(packed.length * 4)
                    .order(ByteOrder.nativeOrder()).asIntBuffer();
            data.put(packed).position(0);
            GLES20.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, prefixBuffer);
            GLES20.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, packed.length * 4, data,
                    GLES20.GL_STATIC_DRAW);
            GLES30.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, prefixBuffer);
            uploadedPrefix = prefix;
        }

        IntBuffer zero = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder()).asIntBuffer();
        zero.put(0).position(0);
        GLES20.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, foundBuffer);
        GLES20.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, 4, zero);

        GLES20.glUseProgram(program);
        GLES30.glUniform1ui(uPrefixLen, prefixBytes.length);
        GLES30.glUniform1ui(uNonceStart, (int) start);
        GLES30.glUniform1ui(uNumHashes, count);
        GLES30.glUniform1ui(uDigits, digits);
        GLES30.glUniform1ui(uNumBlocks, blocks);
        GLES30.glUniform1ui(uDifficulty, difficulty);
        GLES31.glDispatchCompute((count + 63) / 64, 1, 1);
        GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT | GLES31.GL_SHADER_STORAGE_BARRIER_BIT);

        GLES20.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, foundBuffer);
        ByteBuffer mapped = (ByteBuffer) GLES30.glMapBufferRange(
                GLES31.GL_SHADER_STORAGE_BUFFER, 0, FOUND_BYTES, GLES30.GL_MAP_READ_BIT);
        if (mapped == null) throw new IllegalStateException("cannot read the GPU results");
        IntBuffer found = mapped.order(ByteOrder.nativeOrder()).asIntBuffer();
        int hits = Math.min(found.get(0), MAX_FOUND);
        Hit[] result = new Hit[Math.max(hits, 0)];
        for (int i = 0; i < result.length; i++) {
            long nonce = found.get(1 + i) & 0xffffffffL;
            StringBuilder hex = new StringBuilder(64);
            for (int w = 0; w < 8; w++) {
                String word = Long.toHexString(found.get(1 + MAX_FOUND + i * 8 + w) & 0xffffffffL);
                for (int pad = word.length(); pad < 8; pad++) hex.append('0');
                hex.append(word);
            }
            result[i] = new Hit(nonce, hex.toString());
        }
        GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER);
        int error = GLES20.glGetError();
        if (error != GLES20.GL_NO_ERROR) throw new IllegalStateException("GL error 0x" + Integer.toHexString(error));
        return result;
    }
}
