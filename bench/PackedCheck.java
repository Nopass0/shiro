package dev.shiro.motion;

import java.util.Arrays;
import java.util.Random;

/** Standalone tests. The bench classes never enter the Fabric JAR. */
public final class PackedCheck {
    private static int reference(byte[] a, byte[] b, int p, int q, int stride) {
        int sum = 0;
        for (int y = 0; y < 6; y++, p += stride, q += stride)
            for (int x = 0; x < 8; x++) sum += Math.abs((a[p + x] & 255) - (b[q + x] & 255));
        return sum;
    }

    private static void distance(Random random) {
        // Exercise high-bit transitions and all possible adjacent byte pairs.
        byte[] a = new byte[384], b = new byte[384];
        for (int i = 0; i < 256; i++) {
            Arrays.fill(a, (byte) i);
            for (int j = 0; j < 256; j++) {
                Arrays.fill(b, (byte) j);
                if (Packed.sad(a, b, i % 8, j % 8, 64) != 48 * Math.abs(i - j))
                    throw new AssertionError("uniform " + i + " " + j);
            }
        }
        for (int n = 0; n < 32768; n++) {
            random.nextBytes(a);
            random.nextBytes(b);
            int p = n % 57, q = (n / 57) % 57;
            if (Packed.sad(a, b, p, q, 64) != reference(a, b, p, q, 64))
                throw new AssertionError("mixed " + n);
        }
    }

    private static float[] numbers(Random r, int n) {
        float[] arr = new float[n];
        for (int i = 0; i < n; i++) arr[i] = Math.scalb(r.nextFloat() - .5f, r.nextInt(128) - 64);
        return arr;
    }

    private static void matrix(Random r, int rows, int cols) {
        float[] input = numbers(r, cols), bias = numbers(r, rows);
        float[] used = numbers(r, rows * cols), before = used.clone();
        float[] actual = new float[rows];
        Packed.linear(input, actual, Packed.pack(used, rows, cols), bias);
        if (!Arrays.equals(used, before)) throw new AssertionError("modified source");
        for (int row = 0; row < rows; row++) {
            float sum = bias[row];
            for (int i = 0; i < cols; i++) sum += used[row * cols + i] * input[i];
            if (Float.floatToRawIntBits(sum) != Float.floatToRawIntBits(actual[row]))
                throw new AssertionError("row " + row + " of " + rows + " x " + cols);
        }
    }

    public static void main(String[] args) {
        var r = new Random(712058);
        distance(r);
        for (int i = 1; i <= 48; i++)
            for (int n : new int[]{1, 3, 8, 9, 96, 112, 219, 244}) matrix(r, i, n);
        matrix(r, 336, 96);
        matrix(r, 336, 112);
        matrix(r, 96, 244);
        try {
            Packed.pack(new float[4], Integer.MAX_VALUE, 4);
            throw new AssertionError("invalid shape");
        } catch (IllegalArgumentException expected) {}
        System.out.println("Packed 65536 uniform + 32768 heterogeneous byte windows and 387 matrices passed");
    }
}
