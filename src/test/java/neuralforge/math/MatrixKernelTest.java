package neuralforge.math;

import java.util.Arrays;
import java.util.Random;
import static neuralforge.TestHelper.*;

public class MatrixKernelTest{

    public static void main(String[] args){
        long minWork = Matrix.getParallelMinWork();
        int threads = Parallel.getThreads();
        try{
            testDefaults();
            testAgainstTheTextbookLoop();
            testBlockBoundaries();
            testThreadsGiveTheSameBits();
            testSpecialValues();
            testSmallThingsAndErrors();
            testTransposeShapes();
            testTransposeInverse();
            testToArray();
        }finally{
            Matrix.setParallelMinWork(minWork);
            Parallel.setThreads(threads);
        }
        finish();
    }

    private static double[] reference(Matrix a, Matrix b){
        int n = a.rows();
        int m = a.cols();
        int p = b.cols();
        double[] c = new double[n * p];
        for(int i = 0; i < n; i++){
            for(int j = 0; j < p; j++){
                double sum = 0.0;
                for(int k = 0; k < m; k++){
                    sum += a.get(i, k) * b.get(k, j);
                }
                c[i * p + j] = sum;
            }
        }
        return c;
    }

    private static boolean sameAsReference(int n, int m, int p, long seed){
        Random rng = new Random(seed);
        Matrix a = Matrix.randomUniform(n, m, -3, 3, rng);
        Matrix b = Matrix.randomUniform(m, p, -3, 3, rng);
        return Arrays.equals(a.multiply(b).toArray(), reference(a, b));
    }

    private static void testDefaults(){
        check("the default work limit for threads", Matrix.getParallelMinWork() == 200000);
    }

    private static void testAgainstTheTextbookLoop(){
        Parallel.setThreads(1);
        int[] sizes = {1, 2, 3, 4, 5, 7, 8, 9, 31, 33, 63, 64, 65, 100, 129};
        Random pick = new Random(5);
        boolean ok = true;
        int cases = 0;
        for(int i = 0; i < 120; i++){
            int n = sizes[pick.nextInt(sizes.length)];
            int m = sizes[pick.nextInt(sizes.length)];
            int p = sizes[pick.nextInt(sizes.length)];
            boolean same = sameAsReference(n, m, p, i);
            if(!same){
                System.out.println("  differs for " + n + "x" + m + " * " + m + "x" + p);
            }
            ok &= same;
            cases++;
        }
        check("120 random shapes give exactly the numbers of the textbook loop (" + cases + " cases)", ok);
    }

    private static void testBlockBoundaries(){
        Parallel.setThreads(1);
        int[] inner = {1, 2, 3, 4, 5, 63, 64, 65, 66, 67, 68, 127, 128, 129, 130, 131, 192, 193};
        boolean ok = true;
        for(int m : inner){
            ok &= sameAsReference(6, m, 9, m);
            ok &= sameAsReference(1, m, 1, m + 100);
        }
        check("inner sizes around the block and unrolling sizes", ok);
    }

    private static void testThreadsGiveTheSameBits(){
        Matrix.setParallelMinWork(0);
        boolean ok = true;
        int[][] shapes = {{1, 5, 7}, {2, 70, 3}, {3, 64, 64}, {5, 130, 4}, {17, 33, 29}, {64, 65, 66}, {100, 20, 30}, {7, 200, 11}};
        for(int t : new int[]{2, 3, 4, 7, 16}){
            Parallel.setThreads(t);
            for(int[] s : shapes){
                boolean same = sameAsReference(s[0], s[1], s[2], 40 + s[0]);
                if(!same){
                    System.out.println("  differs for " + Arrays.toString(s) + " on " + t + " threads");
                }
                ok &= same;
            }
        }
        check("every shape gives the textbook bits on 2, 3, 4, 7 and 16 threads", ok);

        Matrix.setParallelMinWork(200000);
        Parallel.setThreads(4);
        check("a big product with the normal limit", sameAsReference(64, 784, 128, 3));
        Parallel.setThreads(1);
        check("the same product on 1 thread", sameAsReference(64, 784, 128, 3));

        Matrix.setParallelMinWork(Long.MAX_VALUE);
        Parallel.setThreads(4);
        check("a huge limit keeps it on one thread, same bits", sameAsReference(64, 784, 128, 3));
        Matrix.setParallelMinWork(200000);
        Parallel.setThreads(1);
    }

    private static void testSpecialValues(){
        Parallel.setThreads(1);
        Matrix a = new Matrix(new double[][]{{1, Double.NaN, 2}, {Double.POSITIVE_INFINITY, 0, 1}, {1e308, 1e308, 1e308}});
        Matrix b = new Matrix(new double[][]{{1, 2}, {3, 4}, {Double.NEGATIVE_INFINITY, 1e308}});
        check("NaN, infinity and overflow give what the textbook loop gives", Arrays.equals(a.multiply(b).toArray(), reference(a, b)));

        Matrix zeros = Matrix.zeros(4, 5);
        Matrix random = Matrix.randomUniform(5, 3, -1, 1, new Random(1));
        check("a zero matrix gives zeros", zeros.multiply(random).approxEquals(Matrix.zeros(4, 3), 0.0));

        Matrix identity = Matrix.identity(6);
        Matrix x = Matrix.randomUniform(6, 6, -1, 1, new Random(2));
        check("multiplying by the identity changes nothing", x.multiply(identity).approxEquals(x, 0.0) && identity.multiply(x).approxEquals(x, 0.0));
    }

    private static void testSmallThingsAndErrors(){
        Matrix a = new Matrix(new double[][]{{2}});
        Matrix b = new Matrix(new double[][]{{3}});
        check("1x1", a.multiply(b).get(0, 0) == 6.0);

        Matrix row = new Matrix(new double[][]{{1, 2, 3}});
        Matrix col = new Matrix(new double[][]{{4}, {5}, {6}});
        check("row times column", row.multiply(col).get(0, 0) == 32.0);
        check("column times row has shape 3x3", col.multiply(row).rows() == 3 && col.multiply(row).cols() == 3 && col.multiply(row).get(2, 2) == 18.0);

        expectThrows("shapes that do not fit", () -> row.multiply(row));
        check("the operands are not changed", row.get(0, 2) == 3.0 && col.get(2, 0) == 6.0);
    }

    private static void testTransposeShapes(){
        int[][] shapes = {{1, 1}, {1, 9}, {9, 1}, {3, 5}, {32, 32}, {33, 65}, {64, 64}, {31, 100}, {100, 31}, {97, 129}};
        boolean ok = true;
        for(int[] s : shapes){
            Matrix m = Matrix.randomUniform(s[0], s[1], -1, 1, new Random(s[0] * 1000 + s[1]));
            Matrix t = m.transpose();
            ok &= t.rows() == s[1] && t.cols() == s[0];
            for(int i = 0; i < s[0] && ok; i++){
                for(int j = 0; j < s[1]; j++){
                    ok &= t.get(j, i) == m.get(i, j);
                }
            }
        }
        check("transpose of many shapes, also ones that are not multiples of the tile size", ok);
    }

    private static void testTransposeInverse(){
        Matrix m = Matrix.randomUniform(70, 45, -1, 1, new Random(9));
        check("transposing twice gives the matrix back", m.transpose().transpose().approxEquals(m, 0.0));
        check("the original is not changed", m.rows() == 70 && m.cols() == 45);

        Matrix a = Matrix.randomUniform(7, 11, -1, 1, new Random(1));
        Matrix b = Matrix.randomUniform(11, 5, -1, 1, new Random(2));
        check("(AB)^T = B^T A^T", a.multiply(b).transpose().approxEquals(b.transpose().multiply(a.transpose()), 0.0));
    }

    private static void testToArray(){
        Matrix m = new Matrix(new double[][]{{1, 2}, {3, 4}});
        double[] array = m.toArray();
        check("row after row", Arrays.equals(array, new double[]{1, 2, 3, 4}));
        array[0] = 99;
        check("changing the array does not change the matrix", m.get(0, 0) == 1.0);
    }
}
