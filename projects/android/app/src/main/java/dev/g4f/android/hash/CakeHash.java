package dev.g4f.android.hash;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/**
 * The cake proof of work of g4f.dev's cake baker: find a nonce so that
 * SHA-256("uuid:salt:nonce") (nonce in decimal) starts with at least
 * {@code difficulty} zero bits. Plain Java, so it runs in JVM tests too.
 */
public final class CakeHash {
    private CakeHash() {}

    /** A found nonce and its hex digest. */
    public static final class Found {
        public final long nonce;
        public final String hash;

        Found(long nonce, String hash) {
            this.nonce = nonce;
            this.hash = hash;
        }
    }

    /** Cooperative cancellation for long searches. */
    public interface Cancel {
        boolean cancelled();
    }

    public static String prefix(String uuid, String salt) {
        return uuid + ":" + salt + ":";
    }

    /** Number of decimal digits of a non-negative nonce. */
    public static int digits(long nonce) {
        int digits = 1;
        while (nonce >= 10) {
            nonce /= 10;
            digits++;
        }
        return digits;
    }

    /** First nonce with one more digit, e.g. 100 for 42. */
    public static long nextDigitBoundary(long nonce) {
        long boundary = 10;
        while (boundary <= nonce) boundary *= 10;
        return boundary;
    }

    public static int leadingZeroBits(byte[] digest) {
        int bits = 0;
        for (byte value : digest) {
            int b = value & 0xff;
            if (b == 0) {
                bits += 8;
                continue;
            }
            return bits + Integer.numberOfLeadingZeros(b) - 24;
        }
        return bits;
    }

    public static String hex(byte[] digest) {
        StringBuilder out = new StringBuilder(digest.length * 2);
        for (byte value : digest) {
            out.append(Character.forDigit((value >> 4) & 0xf, 16));
            out.append(Character.forDigit(value & 0xf, 16));
        }
        return out.toString();
    }

    public static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    public static byte[] digest(String prefix, long nonce) {
        return sha256().digest((prefix + nonce).getBytes(StandardCharsets.UTF_8));
    }

    /** Recomputes a nonce's digest: guards against faulty GPU results. */
    public static boolean verify(String prefix, long nonce, int difficulty, String hash) {
        byte[] digest = digest(prefix, nonce);
        return leadingZeroBits(digest) >= difficulty && hex(digest).equals(hash);
    }

    /**
     * Searches nonces [start, start + count) on the CPU. The prefix is hashed
     * once and its digest state cloned per nonce.
     */
    public static Found search(String prefix, long start, long count, int difficulty, Cancel cancel) {
        MessageDigest base = sha256();
        base.update(prefix.getBytes(StandardCharsets.UTF_8));
        byte[] digits = new byte[20];
        try {
            for (long i = 0; i < count; i++) {
                if ((i & 0x3ff) == 0 && cancel != null && cancel.cancelled()) return null;
                long nonce = start + i;
                int length = writeDecimal(nonce, digits);
                MessageDigest md = (MessageDigest) base.clone();
                md.update(digits, digits.length - length, length);
                byte[] digest = md.digest();
                if (leadingZeroBits(digest) >= difficulty) {
                    return new Found(nonce, hex(digest));
                }
            }
        } catch (CloneNotSupportedException e) {
            // Every Android SHA-256 provider is cloneable; be correct anyway.
            for (long i = 0; i < count; i++) {
                if ((i & 0x3ff) == 0 && cancel != null && cancel.cancelled()) return null;
                byte[] digest = digest(prefix, start + i);
                if (leadingZeroBits(digest) >= difficulty) {
                    return new Found(start + i, hex(digest));
                }
            }
        }
        return null;
    }

    /** Writes the decimal digits right-aligned into out; returns their count. */
    static int writeDecimal(long value, byte[] out) {
        int pos = out.length;
        do {
            out[--pos] = (byte) ('0' + (value % 10));
            value /= 10;
        } while (value > 0);
        return out.length - pos;
    }
}
