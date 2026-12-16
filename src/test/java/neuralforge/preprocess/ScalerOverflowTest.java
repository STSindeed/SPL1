package neuralforge.preprocess;

import neuralforge.math.Matrix;
import static neuralforge.TestHelper.*;

public class ScalerOverflowTest{

    public static void main(String[] args){
        testNormalDataIsUnchanged();
        testLargeValues();
        testNearTheLimit();
        testOneHugeOutlier();
        testImputerMean();
        finish();
    }

    private static Matrix column(double... values){
        Matrix m = new Matrix(values.length, 1);
        for(int i = 0; i < values.length; i++){
            m.set(i, 0, values[i]);
        }
        return m;
    }

    private static boolean allFinite(Matrix m){
        for(int i = 0; i < m.rows(); i++){
            for(int j = 0; j < m.cols(); j++){
                if(Double.isNaN(m.get(i, j)) || Double.isInfinite(m.get(i, j))){
                    return false;
                }
            }
        }
        return true;
    }

    private static double[] meanAndStd(Matrix m){
        double sum = 0.0;
        for(int i = 0; i < m.rows(); i++){
            sum += m.get(i, 0);
        }
        double mean = sum / m.rows();
        double squares = 0.0;
        for(int i = 0; i < m.rows(); i++){
            squares += (m.get(i, 0) - mean) * (m.get(i, 0) - mean);
        }
        return new double[]{mean, Math.sqrt(squares / m.rows())};
    }

    private static void testNormalDataIsUnchanged(){
        Matrix data = column(1, 2, 3, 4, 10);
        StandardScaler scaler = new StandardScaler();
        scaler.fit(data);
        Matrix scaled = scaler.transform(data);

        double mean = 4.0;
        double std = Math.sqrt((9 + 4 + 1 + 0 + 36) / 5.0);
        check("first value", scaled.get(0, 0) == (1 - mean) / std);
        check("last value", scaled.get(4, 0) == (10 - mean) / std);
    }

    private static void testLargeValues(){
        double[] values = new double[40];
        for(int i = 0; i < values.length; i++){
            values[i] = 1e300 * (i + 1);
        }
        Matrix data = column(values);
        StandardScaler scaler = new StandardScaler();
        scaler.fit(data);
        Matrix scaled = scaler.transform(data);

        check("values near 1e300 scale to finite numbers", allFinite(scaled));
        double[] stats = meanAndStd(scaled);
        check("mean is 0 (" + stats[0] + ")", near(stats[0], 0.0, 1e-9));
        check("standard deviation is 1 (" + stats[1] + ")", near(stats[1], 1.0, 1e-9));

        check("the order of the values is kept", scaled.get(0, 0) < scaled.get(20, 0) && scaled.get(20, 0) < scaled.get(39, 0));
    }

    private static void testNearTheLimit(){
        double[] values = new double[40];
        for(int i = 0; i < values.length; i++){
            values[i] = i % 2 == 0 ? 1.7e308 : -1.7e308;
        }
        Matrix data = column(values);
        StandardScaler scaler = new StandardScaler();
        scaler.fit(data);
        Matrix scaled = scaler.transform(data);

        check("values near the limit scale to finite numbers", allFinite(scaled));
        double[] stats = meanAndStd(scaled);
        check("mean is 0", near(stats[0], 0.0, 1e-9));
        check("standard deviation is 1", near(stats[1], 1.0, 1e-9));
        check("signs are kept", scaled.get(0, 0) > 0 && scaled.get(1, 0) < 0);
    }

    private static void testOneHugeOutlier(){
        double[] values = new double[30];
        for(int i = 0; i < values.length; i++){
            values[i] = -1.7e308;
        }
        values[0] = 1.7e308;
        Matrix data = column(values);
        StandardScaler scaler = new StandardScaler();
        scaler.fit(data);
        Matrix scaled = scaler.transform(data);
        check("one huge outlier does not give infinity", allFinite(scaled));
        check("the outlier is the largest", scaled.get(0, 0) > scaled.get(1, 0));
    }

    private static void testImputerMean(){
        Matrix data = new Matrix(4, 1);
        data.set(0, 0, 1.7e308);
        data.set(1, 0, 1.7e308);
        data.set(2, 0, 1.7e308);
        data.set(3, 0, Double.NaN);

        Imputer imputer = new Imputer(Imputer.Strategy.MEAN);
        imputer.fit(data);
        Matrix filled = imputer.transform(data);
        check("the mean of huge values is finite", allFinite(filled));
        check("and it is the right value", near(filled.get(3, 0) / 1.7e308, 1.0, 1e-9));
    }
}
