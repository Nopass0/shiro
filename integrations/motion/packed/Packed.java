package dev.shiro.motion;

import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;

/** Scalar Java 21 kernels. The old and new policies use the same binary weights. */
final class Packed {
    private Packed() {}

    // Plain (not volatile) unaligned reads. The caller owns both images.
    private static final VarHandle ROW =
            MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);
    private static final long SIGN = 0x8080808080808080L;
    private static final long LOW = 0x00ff00ff00ff00ffL;

    /** Four sums of two byte distances, each stored in an unsigned halfword. */
    static long distances(long a, long b) {
        // Set bit 7 in the minuend only. Each lane is then in [1,255]
        // after subtraction, precluding even a single cross-byte borrow.
        long high = a ^ b;
        long left = (a | SIGN) - (b & ~SIGN);
        long right = (b | SIGN) - (a & ~SIGN);
        // Different high bits: a's high bit decides which is greater.
        // Equal high bits: compare the lower seven bits via left instead.
        long choose = ((left & ~high) | (a & high)) & SIGN;
        long mask = (choose >>> 7) * 255;
        // Equal high bits require removing the extra 128 again.
        long v = ((left & mask) | (right & ~mask)) ^ (~high & SIGN);
        return (v & LOW) + ((v >>> 8) & LOW);
    }

    static int sad(byte[] a, byte[] b, int p, int q, int stride) {
        long total = 0;
        for (int i = 0; i < 6; i++, p += stride, q += stride)
            total += distances((long) ROW.get(a, p), (long) ROW.get(b, q));
        // At most 6*8*255 = 12,240 across all four partial sums.
        return (int) ((total * 0x0001000100010001L) >>> 48);
    }

    /** Interleave eight rows once on load. Keep incomplete tails in row order. */
    static float[] pack(float[] raw, int rows, int cols) {
        if (rows <= 0 || cols <= 0 || (long) rows * cols != raw.length)
            throw new IllegalArgumentException("Matrix dimensions");
        float[] packed = raw.clone();
        int dst = 0;
        for (int j = 0; j <= rows - 8; j += 8)
            for (int col = 0; col < cols; col++)
                for (int row = 0; row < 8; row++)
                    packed[dst++] = raw[(j + row) * cols + col];
        return packed;
    }

    /** Independent accumulators. Never reorder or fuse a single row's terms. */
    static void linear(float[] in, float[] out, float[] weights, float[] bias) {
        int index = 0;
        int j = 0;
        for (; j <= out.length - 8; j += 8) {
            float a = bias[j], b = bias[j + 1], c = bias[j + 2], d = bias[j + 3];
            float e = bias[j + 4], f = bias[j + 5], g = bias[j + 6], h = bias[j + 7];
            for (float v : in) {
                a += v * weights[index++];
                b += v * weights[index++];
                c += v * weights[index++];
                d += v * weights[index++];
                e += v * weights[index++];
                f += v * weights[index++];
                g += v * weights[index++];
                h += v * weights[index++];
            }
            out[j] = a;
            out[j + 1] = b;
            out[j + 2] = c;
            out[j + 3] = d;
            out[j + 4] = e;
            out[j + 5] = f;
            out[j + 6] = g;
            out[j + 7] = h;
        }
        for (; j < out.length; j++) {
            float sum = bias[j];
            for (float v : in) sum += weights[index++] * v;
            out[j] = sum;
        }
    }
}
