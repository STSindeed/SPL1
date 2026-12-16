package neuralforge.preprocess;

import neuralforge.math.Matrix;

public class StandardScaler implements Scaler{

    private static final double MIN_STD = 1e-12;

    private double[] mean;
    private double[] std;

    @Override
    public void fit(Matrix data){
        int rows = data.rows();
        int cols = data.cols();
        mean = new double[cols];
        std = new double[cols];

        for(int j = 0; j < cols; j++){
            double sum = 0.0;
            for(int i = 0; i < rows; i++){
                sum += data.get(i, j);
            }
            mean[j] = sum / rows;

            double squares = 0.0;
            for(int i = 0; i < rows; i++){
                double diff = data.get(i, j) - mean[j];
                squares += diff * diff;
            }
            std[j] = Math.sqrt(squares / rows);

            if(!isUsable(mean[j]) || !isUsable(std[j])){
                mean[j] = safeMean(data, j);
                std[j] = safeStd(data, j, mean[j]);
            }

            if(std[j] < MIN_STD){
                std[j] = 1.0;
            }
        }
    }

    private static boolean isUsable(double value){
        return !Double.isNaN(value) && !Double.isInfinite(value);
    }

    private static double safeMean(Matrix data, int column){
        double mean = 0.0;
        for(int i = 0; i < data.rows(); i++){
            mean += data.get(i, column) / data.rows();
        }
        return mean;
    }

    private static double safeStd(Matrix data, int column, double mean){
        int rows = data.rows();

        double largestHalf = 0.0;
        for(int i = 0; i < rows; i++){
            largestHalf = Math.max(largestHalf, Math.abs(data.get(i, column) * 0.5 - mean * 0.5));
        }
        if(largestHalf == 0.0){
            return 0.0;
        }

        double squares = 0.0;
        for(int i = 0; i < rows; i++){
            double ratio = (data.get(i, column) * 0.5 - mean * 0.5) / largestHalf;
            squares += ratio * ratio;
        }
        double std = 2.0 * largestHalf * Math.sqrt(squares / rows);

        return Double.isInfinite(std) ? Double.MAX_VALUE : std;
    }

    @Override
    public Matrix transform(Matrix data){
        checkReady(data);
        Matrix result = new Matrix(data.rows(), data.cols());
        for(int i = 0; i < data.rows(); i++){
            for(int j = 0; j < data.cols(); j++){
                double x = data.get(i, j);
                double z = (x - mean[j]) / std[j];

                if(Double.isInfinite(z) || Double.isNaN(z)){
                    z = (x * 0.5 - mean[j] * 0.5) / (std[j] * 0.5);
                }
                result.set(i, j, z);
            }
        }
        return result;
    }

    public Matrix inverseTransform(Matrix data){
        checkReady(data);
        Matrix result = new Matrix(data.rows(), data.cols());
        for(int i = 0; i < data.rows(); i++){
            for(int j = 0; j < data.cols(); j++){
                result.set(i, j, data.get(i, j) * std[j] + mean[j]);
            }
        }
        return result;
    }

    public static StandardScaler restore(double[] mean, double[] std){
        if(mean.length != std.length || mean.length == 0){
            throw new IllegalArgumentException("mean and std must have the same, non-zero length");
        }
        for(int j = 0; j < std.length; j++){
            if(!(std[j] > 0.0) || Double.isInfinite(std[j]) || Double.isNaN(mean[j]) || Double.isInfinite(mean[j])){
                throw new IllegalArgumentException("column " + j + " has an impossible mean or standard deviation");
            }
        }
        StandardScaler scaler = new StandardScaler();
        scaler.mean = mean.clone();
        scaler.std = std.clone();
        return scaler;
    }

    public double[] getMean(){
        checkFitted();
        return mean.clone();
    }

    public double[] getStd(){
        checkFitted();
        return std.clone();
    }

    @Override
    public String name(){
        return "standard";
    }

    private void checkFitted(){
        if(mean == null){
            throw new IllegalStateException("call fit() first");
        }
    }

    private void checkReady(Matrix data){
        checkFitted();
        if(data.cols() != mean.length){
            throw new IllegalArgumentException("scaler was fitted on " + mean.length + " columns but the data has " + data.cols());
        }
    }
}
