package neuralforge.gui;

import java.util.Arrays;
import static neuralforge.TestHelper.*;

public class DigitCenteringTest{

    public static void main(String[] args){
        testBoundingBox();
        testCenterOfMass();
        testMovesTheDigitToTheMiddle();
        testZoom();
        testSamePlaceWhereverTheDigitWas();
        testEmptyPicture();
        testInputIsKept();
        testOtherSizes();
        testErrors();
        finish();
    }

    private static double[] letterT(int side, double left, double top){
        PixelCanvas canvas = new PixelCanvas(side);
        canvas.drawLine(left, top, left + 10, top);
        canvas.drawLine(left + 5, top, left + 5, top + 12);
        return canvas.getPixels();
    }

    private static void testBoundingBox(){
        double[] picture = new double[8 * 8];
        check("no ink, no box", DigitCentering.boundingBox(picture, 8) == null);

        picture[2 * 8 + 3] = 1.0;
        picture[5 * 8 + 6] = 0.5;
        check("box of two pixels", Arrays.equals(DigitCentering.boundingBox(picture, 8), new int[]{2, 5, 3, 6}));

        picture[0] = 0.05;
        check("faint pixel is not ink", Arrays.equals(DigitCentering.boundingBox(picture, 8), new int[]{2, 5, 3, 6}));
    }

    private static void testCenterOfMass(){
        double[] picture = new double[8 * 8];
        check("black picture has no centre", DigitCentering.centerOfMass(picture, 8) == null);

        picture[2 * 8 + 5] = 1.0;
        double[] mass = DigitCentering.centerOfMass(picture, 8);
        check("single pixel: x is the column", near(mass[0], 5.0, 1e-12));
        check("single pixel: y is the row", near(mass[1], 2.0, 1e-12));

        picture[2 * 8 + 1] = 0.3333333333333333;
        picture[2 * 8 + 5] = 1.0;
        mass = DigitCentering.centerOfMass(picture, 8);
        check("weights count", near(mass[0], (1 * 0.3333333333333333 + 5 * 1.0) / (1.3333333333333333), 1e-12));
    }

    private static void testMovesTheDigitToTheMiddle(){
        double[][] places = {{1, 1}, {9, 8}, {16, 14}};
        for(double[] place : places){
            double[] centred = DigitCentering.center(letterT(28, place[0], place[1]), 28);
            double[] mass = DigitCentering.centerOfMass(centred, 28);
            check("centre of mass x at (" + place[0] + ", " + place[1] + ")", near(mass[0], 14.0, 0.3));
            check("centre of mass y at (" + place[0] + ", " + place[1] + ")", near(mass[1], 14.0, 0.3));
        }
    }

    private static void testZoom(){
        PixelCanvas small = new PixelCanvas(28);
        small.drawLine(10, 10, 10, 17);
        double[] zoomedIn = DigitCentering.center(small.getPixels(), 28);
        int[] box = DigitCentering.boundingBox(zoomedIn, 28);
        int longer = Math.max(box[1] - box[0] + 1, box[3] - box[2] + 1);
        check("small digit grows to about 20 (was " + longer + ")", longer >= 18 && longer <= 24);

        PixelCanvas large = new PixelCanvas(28);
        large.drawLine(14, 1, 14, 26);
        large.drawLine(4, 14, 24, 14);
        double[] zoomedOut = DigitCentering.center(large.getPixels(), 28);
        box = DigitCentering.boundingBox(zoomedOut, 28);
        longer = Math.max(box[1] - box[0] + 1, box[3] - box[2] + 1);
        check("large digit shrinks to about 20 (was " + longer + ")", longer >= 17 && longer <= 23);

        PixelCanvas dot = new PixelCanvas(28);
        dot.stamp(5.5, 5.5);
        double[] dotCentred = DigitCentering.center(dot.getPixels(), 28);
        box = DigitCentering.boundingBox(dotCentred, 28);
        longer = Math.max(box[1] - box[0] + 1, box[3] - box[2] + 1);
        check("a dot stays small (" + longer + ")", longer < 14);

        PixelCanvas tall = new PixelCanvas(28);
        tall.drawLine(8, 4, 8, 20);
        box = DigitCentering.boundingBox(DigitCentering.center(tall.getPixels(), 28), 28);
        check("tall stays tall", (box[1] - box[0]) > 2 * (box[3] - box[2]));
    }

    private static void testSamePlaceWhereverTheDigitWas(){
        double[] a = DigitCentering.center(letterT(28, 5, 5), 28);
        double[] b = DigitCentering.center(letterT(28, 9, 8), 28);
        double biggest = 0.0;
        for(int i = 0; i < a.length; i++){
            biggest = Math.max(biggest, Math.abs(a[i] - b[i]));
        }
        check("shifted copies give the same picture (difference " + biggest + ")", biggest < 1e-6);

        double[] again = DigitCentering.center(a, 28);
        double sum = 0.0;
        for(int i = 0; i < a.length; i++){
            sum += Math.abs(a[i] - again[i]);
        }
        check("second centring is close to a no-op (mean difference " + sum / a.length + ")", sum / a.length < 0.02);

        boolean inRange = true;
        for(double value : a){
            if(value < 0.0 || value > 1.0){
                inRange = false;
            }
        }
        check("values stay between 0 and 1", inRange);
    }

    private static void testEmptyPicture(){
        double[] empty = new double[28 * 28];
        double[] result = DigitCentering.center(empty, 28);
        check("empty stays empty", Arrays.equals(empty, result));
        check("result is a copy", result != empty);
    }

    private static void testInputIsKept(){
        double[] picture = letterT(28, 2, 3);
        double[] before = picture.clone();
        DigitCentering.center(picture, 28);
        check("the input is not changed", Arrays.equals(before, picture));
    }

    private static void testOtherSizes(){
        PixelCanvas canvas = new PixelCanvas(10);
        canvas.drawLine(0.5, 0.5, 3.5, 0.5);
        double[] centred = DigitCentering.center(canvas.getPixels(), 10);
        double[] mass = DigitCentering.centerOfMass(centred, 10);
        check("10 x 10: centre x", near(mass[0], 5.0, 0.5));
        check("10 x 10: centre y", near(mass[1], 5.0, 0.5));
        check("4 x 4 works", DigitCentering.center(new double[16], 4).length == 16);
    }

    private static void testErrors(){
        expectThrows("wrong length", () -> DigitCentering.center(new double[10], 28));
        expectThrows("side zero", () -> DigitCentering.center(new double[0], 0));
        expectThrows("box: wrong length", () -> DigitCentering.boundingBox(new double[5], 2));
        expectThrows("mass: wrong length", () -> DigitCentering.centerOfMass(new double[5], 2));
    }
}
