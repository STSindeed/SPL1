package neuralforge.augment;

import neuralforge.math.Matrix;
import java.util.Random;

public class ImageAugmenter implements BatchAugmenter{

    private final int side;
    private final double maxShift;
    private final double maxRotation;
    private final double maxScaleChange;
    private final Random rng;

    public ImageAugmenter(int side, double maxShift, double maxRotationDegrees, double maxScaleChange, long seed){
        if(side < 2 || side > 512){
            throw new IllegalArgumentException("the side of the pictures must be between 2 and 512, got " + side);
        }
        if(!(maxShift >= 0.0) || maxShift > side / 2.0){
            throw new IllegalArgumentException("the shift must be between 0 and half the side (" + side / 2.0 + "), got " + maxShift);
        }
        if(!(maxRotationDegrees >= 0.0) || maxRotationDegrees > 45.0){
            throw new IllegalArgumentException("the rotation must be between 0 and 45 degrees, got " + maxRotationDegrees);
        }
        if(!(maxScaleChange >= 0.0) || maxScaleChange > 0.5){
            throw new IllegalArgumentException("the scale change must be between 0 and 0.5, got " + maxScaleChange);
        }
        this.side = side;
        this.maxShift = maxShift;
        this.maxRotation = Math.toRadians(maxRotationDegrees);
        this.maxScaleChange = maxScaleChange;
        this.rng = new Random(seed);
    }

    public int getSide(){
        return side;
    }

    public boolean isActive(){
        return maxShift > 0.0 || maxRotation > 0.0 || maxScaleChange > 0.0;
    }

    @Override
    public Matrix augment(Matrix batch){
        if(batch.cols() != side * side){
            throw new IllegalArgumentException("pictures of " + side + "x" + side + " have " + side * side + " values, but the data has " + batch.cols() + " columns");
        }

        int pixels = side * side;
        double[] source = new double[pixels];
        double[] target = new double[pixels];
        Matrix result = new Matrix(batch.rows(), batch.cols());

        for(int row = 0; row < batch.rows(); row++){

            double angle = draw(maxRotation);
            double scale = 1.0 + draw(maxScaleChange);
            double dx = draw(maxShift);
            double dy = draw(maxShift);

            for(int i = 0; i < pixels; i++){
                source[i] = batch.get(row, i);
            }
            transform(source, target, side, angle, scale, dx, dy);
            for(int i = 0; i < pixels; i++){
                result.set(row, i, target[i]);
            }
        }
        return result;
    }

    private double draw(double limit){
        return (rng.nextDouble() * 2.0 - 1.0) * limit;
    }

    public static void transform(double[] source, double[] target, int side, double angle, double scale, double dx, double dy){
        double centre = (side - 1) / 2.0;
        double cos = Math.cos(angle);
        double sin = Math.sin(angle);

        for(int y = 0; y < side; y++){
            for(int x = 0; x < side; x++){

                double u = (x - centre - dx) / scale;
                double v = (y - centre - dy) / scale;

                double sx = cos * u + sin * v + centre;
                double sy = -sin * u + cos * v + centre;

                target[y * side + x] = sample(source, side, sx, sy);
            }
        }
    }

    private static double sample(double[] picture, int side, double x, double y){
        int x0 = (int) Math.floor(x);
        int y0 = (int) Math.floor(y);
        double fx = x - x0;
        double fy = y - y0;

        double v00 = pixel(picture, side, x0, y0);
        double v10 = pixel(picture, side, x0 + 1, y0);
        double v01 = pixel(picture, side, x0, y0 + 1);
        double v11 = pixel(picture, side, x0 + 1, y0 + 1);

        double top = v00 + fx * (v10 - v00);
        double bottom = v01 + fx * (v11 - v01);
        return top + fy * (bottom - top);
    }

    private static double pixel(double[] picture, int side, int x, int y){
        if(x < 0 || y < 0 || x >= side || y >= side){
            return 0.0;
        }
        return picture[y * side + x];
    }
}
