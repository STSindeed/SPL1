package neuralforge.gui;

import neuralforge.augment.ImageAugmenter;

public class DigitCentering{

    private static final double BOX_SHARE = 20.0 / 28.0;

    private static final double TARGET_SHARE = 0.5;

    private static final double INK = 0.1;

    private static final double MIN_SCALE = 0.4;
    private static final double MAX_SCALE = 3.0;

    private DigitCentering(){
    }

    public static double[] center(double[] pixels, int side){
        checkPicture(pixels, side);

        int[] box = boundingBox(pixels, side);
        double[] mass = centerOfMass(pixels, side);
        if(box == null || mass == null){
            return pixels.clone();
        }

        int height = box[1] - box[0] + 1;
        int width = box[3] - box[2] + 1;
        double longer = Math.max(height, width);
        double scale = side * BOX_SHARE / longer;
        scale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, scale));

        double middle = (side - 1) / 2.0;
        double target = side * TARGET_SHARE;
        double dx = target - middle - scale * (mass[0] - middle);
        double dy = target - middle - scale * (mass[1] - middle);

        double[] result = new double[pixels.length];
        ImageAugmenter.transform(pixels, result, side, 0.0, scale, dx, dy);
        return result;
    }

    public static int[] boundingBox(double[] pixels, int side){
        checkPicture(pixels, side);

        int firstRow = side;
        int lastRow = -1;
        int firstCol = side;
        int lastCol = -1;

        for(int row = 0; row < side; row++){
            for(int col = 0; col < side; col++){
                if(pixels[row * side + col] > INK){
                    firstRow = Math.min(firstRow, row);
                    lastRow = Math.max(lastRow, row);
                    firstCol = Math.min(firstCol, col);
                    lastCol = Math.max(lastCol, col);
                }
            }
        }

        if(lastRow == -1){
            return null;
        }
        return new int[]{firstRow, lastRow, firstCol, lastCol};
    }

    public static double[] centerOfMass(double[] pixels, int side){
        checkPicture(pixels, side);

        double total = 0.0;
        double sumX = 0.0;
        double sumY = 0.0;

        for(int row = 0; row < side; row++){
            for(int col = 0; col < side; col++){
                double value = pixels[row * side + col];
                total += value;
                sumX += value * col;
                sumY += value * row;
            }
        }

        if(total <= 0.0){
            return null;
        }
        return new double[]{sumX / total, sumY / total};
    }

    private static void checkPicture(double[] pixels, int side){
        if(side <= 0){
            throw new IllegalArgumentException("side must be positive, got " + side);
        }
        if(pixels.length != side * side){
            throw new IllegalArgumentException("a " + side + " x " + side + " picture needs " + side * side + " values but got " + pixels.length);
        }
    }
}
