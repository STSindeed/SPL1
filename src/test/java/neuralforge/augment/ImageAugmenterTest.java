package neuralforge.augment;

import neuralforge.math.Matrix;
import java.util.Random;
import static neuralforge.TestHelper.*;

public class ImageAugmenterTest{

    private static final int SIDE = 28;

    public static void main(String[] args){
        testValidation();
        testIdentity();
        testIntegerShifts();
        testHalfPixelShift();
        testQuarterTurns();
        testZoom();
        testRangeOfValues();
        testBatchBasics();
        testReproducible();
        testRowsAreIndependent();
        testShiftStaysInRange();
        testErrors();
        finish();
    }

    private static double[] ramp(int side){
        double[] picture = new double[side * side];
        for(int i = 0; i < picture.length; i++){
            picture[i] = (i % 97) / 97.0;
        }
        return picture;
    }

    private static double[] apply(double[] source, double angle, double scale, double dx, double dy){
        double[] target = new double[source.length];
        ImageAugmenter.transform(source, target, SIDE, angle, scale, dx, dy);
        return target;
    }

    private static void testValidation(){
        expectThrows("side 1", () -> new ImageAugmenter(1, 0, 0, 0, 1));
        expectThrows("huge side", () -> new ImageAugmenter(1000, 0, 0, 0, 1));
        expectThrows("negative shift", () -> new ImageAugmenter(28, -1, 0, 0, 1));
        expectThrows("shift over half the picture", () -> new ImageAugmenter(28, 15, 0, 0, 1));
        expectThrows("NaN shift", () -> new ImageAugmenter(28, Double.NaN, 0, 0, 1));
        expectThrows("negative rotation", () -> new ImageAugmenter(28, 0, -1, 0, 1));
        expectThrows("rotation over 45 degrees", () -> new ImageAugmenter(28, 0, 50, 0, 1));
        expectThrows("negative scale change", () -> new ImageAugmenter(28, 0, 0, -0.1, 1));
        expectThrows("scale change over 0.5", () -> new ImageAugmenter(28, 0, 0, 0.6, 1));

        check("all zero is not active", !new ImageAugmenter(28, 0, 0, 0, 1).isActive());
        check("a shift makes it active", new ImageAugmenter(28, 1, 0, 0, 1).isActive());
        check("a rotation makes it active", new ImageAugmenter(28, 0, 5, 0, 1).isActive());
        check("a scale makes it active", new ImageAugmenter(28, 0, 0, 0.1, 1).isActive());
        check("the side", new ImageAugmenter(28, 0, 0, 0, 1).getSide() == 28);
    }

    private static void testIdentity(){
        double[] picture = ramp(SIDE);
        double[] same = apply(picture, 0.0, 1.0, 0.0, 0.0);
        check("angle 0, scale 1, no shift: exactly the same picture", java.util.Arrays.equals(same, picture));
    }

    private static void testIntegerShifts(){
        double[] picture = ramp(SIDE);
        double[] right = apply(picture, 0.0, 1.0, 2.0, 0.0);
        boolean ok = true;
        for(int y = 0; y < SIDE; y++){
            for(int x = 0; x < SIDE; x++){
                double expected = x >= 2 ? picture[y * SIDE + (x - 2)] : 0.0;
                ok &= right[y * SIDE + x] == expected;
            }
        }
        check("2 pixels to the right", ok);

        double[] downLeft = apply(picture, 0.0, 1.0, -3.0, 1.0);
        ok = true;
        for(int y = 0; y < SIDE; y++){
            for(int x = 0; x < SIDE; x++){
                int sx = x + 3;
                int sy = y - 1;
                double expected = sx < SIDE && sy >= 0 ? picture[sy * SIDE + sx] : 0.0;
                ok &= downLeft[y * SIDE + x] == expected;
            }
        }
        check("3 pixels to the left and 1 down", ok);
    }

    private static void testHalfPixelShift(){
        double[] picture = ramp(SIDE);
        double[] shifted = apply(picture, 0.0, 1.0, 0.5, 0.0);
        boolean ok = true;
        for(int y = 0; y < SIDE; y++){
            for(int x = 1; x < SIDE; x++){
                double expected = (picture[y * SIDE + x - 1] + picture[y * SIDE + x]) / 2.0;
                ok &= Math.abs(shifted[y * SIDE + x] - expected) < 1e-12;
            }
        }
        check("half a pixel to the right is the mean of two neighbours", ok);
    }

    private static void testQuarterTurns(){
        double[] picture = ramp(SIDE);
        double[] quarter = apply(picture, Math.PI / 2, 1.0, 0.0, 0.0);
        boolean ok = true;
        for(int y = 0; y < SIDE; y++){
            for(int x = 0; x < SIDE; x++){
                ok &= Math.abs(quarter[y * SIDE + x] - picture[(SIDE - 1 - x) * SIDE + y]) < 1e-9;
            }
        }
        check("90 degrees: pixel (x, y) comes from (y, 27 - x)", ok);

        double[] half = apply(picture, Math.PI, 1.0, 0.0, 0.0);
        ok = true;
        for(int y = 0; y < SIDE; y++){
            for(int x = 0; x < SIDE; x++){
                ok &= Math.abs(half[y * SIDE + x] - picture[(SIDE - 1 - y) * SIDE + (SIDE - 1 - x)]) < 1e-9;
            }
        }
        check("180 degrees: the picture upside down and mirrored", ok);

        double[] back = apply(apply(picture, Math.PI / 2, 1.0, 0.0, 0.0), -Math.PI / 2, 1.0, 0.0, 0.0);
        boolean same = true;
        for(int i = 0; i < picture.length; i++){
            same &= Math.abs(back[i] - picture[i]) < 1e-9;
        }
        check("turning there and back gives the picture again", same);
    }

    private static void testZoom(){
        double[] ones = new double[SIDE * SIDE];
        java.util.Arrays.fill(ones, 1.0);

        double[] smaller = apply(ones, 0.0, 0.5, 0.0, 0.0);
        double sumSmaller = 0;
        for(double v : smaller){
            sumSmaller += v;
        }
        check("zoomed out: the white square shrinks to about a quarter, got " + sumSmaller, sumSmaller > 0.2 * ones.length && sumSmaller < 0.3 * ones.length);
        check("the corners are black", smaller[0] == 0.0 && smaller[SIDE * SIDE - 1] == 0.0);
        check("the middle is white", smaller[14 * SIDE + 14] == 1.0);

        double[] bigger = apply(ones, 0.0, 2.0, 0.0, 0.0);
        boolean allWhite = true;
        for(double v : bigger){
            allWhite &= v == 1.0;
        }
        check("zoomed in on a white picture: still all white", allWhite);
    }

    private static void testRangeOfValues(){
        Random rng = new Random(1);
        double[] picture = new double[SIDE * SIDE];
        for(int i = 0; i < picture.length; i++){
            picture[i] = rng.nextDouble();
        }
        boolean inside = true;
        for(int k = 0; k < 200; k++){
            double[] out = apply(picture, (rng.nextDouble() - 0.5) * 1.2, 0.8 + rng.nextDouble() * 0.4, (rng.nextDouble() - 0.5) * 8, (rng.nextDouble() - 0.5) * 8);
            for(double v : out){
                inside &= v >= 0.0 && v <= 1.0 && !Double.isNaN(v);
            }
        }
        check("the values stay between 0 and 1 (a mix of values in [0, 1] cannot leave it)", inside);
    }

    private static Matrix pictures(int count, long seed){
        Random rng = new Random(seed);
        Matrix m = new Matrix(count, SIDE * SIDE);
        for(int i = 0; i < count; i++){
            for(int j = 0; j < SIDE * SIDE; j++){
                m.set(i, j, rng.nextDouble());
            }
        }
        return m;
    }

    private static void testBatchBasics(){
        Matrix batch = pictures(6, 2);
        Matrix copy = batch.copy();

        ImageAugmenter augmenter = new ImageAugmenter(SIDE, 2, 8, 0.1, 3);
        Matrix out = augmenter.augment(batch);
        check("same shape", out.rows() == 6 && out.cols() == SIDE * SIDE);
        check("the input is not changed", batch.approxEquals(copy, 0.0));
        check("the pictures are changed", !out.approxEquals(batch, 1e-9));

        ImageAugmenter off = new ImageAugmenter(SIDE, 0, 0, 0, 3);
        check("with everything off the pictures stay the same", off.augment(batch).approxEquals(batch, 0.0));
    }

    private static void testReproducible(){
        Matrix batch = pictures(5, 4);
        Matrix a = new ImageAugmenter(SIDE, 2, 8, 0.1, 11).augment(batch);
        Matrix b = new ImageAugmenter(SIDE, 2, 8, 0.1, 11).augment(batch);
        Matrix c = new ImageAugmenter(SIDE, 2, 8, 0.1, 12).augment(batch);
        check("same seed, same pictures", a.approxEquals(b, 0.0));
        check("another seed, other pictures", !a.approxEquals(c, 1e-9));

        ImageAugmenter augmenter = new ImageAugmenter(SIDE, 2, 8, 0.1, 5);
        check("every call draws new changes", !augmenter.augment(batch).approxEquals(augmenter.augment(batch), 1e-9));
    }

    private static void testRowsAreIndependent(){
        Matrix one = pictures(1, 8);
        Matrix same = new Matrix(4, SIDE * SIDE);
        for(int i = 0; i < 4; i++){
            for(int j = 0; j < SIDE * SIDE; j++){
                same.set(i, j, one.get(0, j));
            }
        }
        Matrix out = new ImageAugmenter(SIDE, 2, 8, 0.1, 9).augment(same);
        boolean different = true;
        for(int i = 1; i < 4; i++){
            boolean equal = true;
            for(int j = 0; j < SIDE * SIDE; j++){
                equal &= out.get(i, j) == out.get(0, j);
            }
            different &= !equal;
        }
        check("four copies of one picture get four different changes", different);
    }

    private static void testShiftStaysInRange(){
        double[] spot = new double[SIDE * SIDE];
        spot[14 * SIDE + 14] = 1.0;
        Matrix batch = new Matrix(300, SIDE * SIDE);
        for(int i = 0; i < 300; i++){
            batch.set(i, 14 * SIDE + 14, 1.0);
        }
        Matrix out = new ImageAugmenter(SIDE, 2, 0, 0, 7).augment(batch);

        double maxShift = 0.0;
        double meanX = 0.0;
        for(int i = 0; i < 300; i++){
            double mass = 0.0;
            double cx = 0.0;
            double cy = 0.0;
            for(int y = 0; y < SIDE; y++){
                for(int x = 0; x < SIDE; x++){
                    double v = out.get(i, y * SIDE + x);
                    mass += v;
                    cx += v * x;
                    cy += v * y;
                }
            }
            cx /= mass;
            cy /= mass;
            maxShift = Math.max(maxShift, Math.max(Math.abs(cx - 14), Math.abs(cy - 14)));
            meanX += cx - 14;
        }
        check("no shift is larger than 2 pixels, largest " + maxShift, maxShift <= 2.0001);
        check("and shifts that large do happen", maxShift > 1.5);
        check("the shifts are centred on 0 (mean " + meanX / 300 + ")", Math.abs(meanX / 300) < 0.3);
    }

    private static void testErrors(){
        ImageAugmenter augmenter = new ImageAugmenter(SIDE, 1, 0, 0, 1);
        expectThrows("pictures of the wrong size", () -> augmenter.augment(new Matrix(2, 100)));
        String message = null;
        try{
            augmenter.augment(new Matrix(2, 100));
        }catch(IllegalArgumentException e){
            message = e.getMessage();
        }
        check("the message says what is expected, got " + message, message != null && message.contains("784") && message.contains("100 columns"));
    }
}
