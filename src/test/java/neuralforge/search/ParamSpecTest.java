package neuralforge.search;

import java.util.Arrays;
import java.util.Random;
import static neuralforge.TestHelper.*;

public class ParamSpecTest{

    public static void main(String[] args){
        testGrid();
        testRange();
        testContinuousKinds();
        testErrors();
        testFiniteness();
        testUniformSampling();
        testLogSampling();
        testIntSampling();
        testListSampling();
        testFormat();
        testDescribe();
        finish();
    }

    private static String messageOf(String text){
        try{
            ParamSpec.parse(text);
        }catch(IllegalArgumentException e){
            return e.getMessage();
        }
        return null;
    }

    private static void testGrid(){
        ParamSpec spec = ParamSpec.parse("grid 0.001 | 0.01 |  0.1");
        check("kind", spec.getKind() == ParamSpec.Kind.GRID);
        check("values in order, trimmed", spec.values().toString().equals("[0.001, 0.01, 0.1]"));
        check("size", spec.size() == 3);
        check("kind name is not case sensitive", ParamSpec.parse("GRID a | b").values().size() == 2);

        check("commas inside a value", ParamSpec.parse("grid 8 | 32, 16 | none").values().toString().equals("[8, 32, 16, none]"));
        check("repeated values are kept once", ParamSpec.parse("grid a | b | a").values().toString().equals("[a, b]"));
        check("a single value", ParamSpec.parse("grid 5").size() == 1);

        String copy = spec.values().toString();
        spec.values().add("x");
        check("values() returns a copy", spec.values().toString().equals(copy));
    }

    private static void testRange(){
        check("whole numbers", ParamSpec.parse("range 16 64 16").values().toString().equals("[16, 32, 48, 64]"));
        check("the end is included only if it is reached", ParamSpec.parse("range 1 10 4").values().toString().equals("[1, 5, 9]"));
        check("decimals", ParamSpec.parse("range 0 0.5 0.1").values().toString().equals("[0, 0.1, 0.2, 0.3, 0.4, 0.5]"));
        check("one value when lo = hi", ParamSpec.parse("range 3 3 1").values().toString().equals("[3]"));
        check("a range is finite", ParamSpec.parse("range 1 5 1").isFinite());
    }

    private static void testContinuousKinds(){
        check("uniform", ParamSpec.parse("uniform 0 0.4").getKind() == ParamSpec.Kind.UNIFORM);
        check("log", ParamSpec.parse("log 0.0001 0.1").getKind() == ParamSpec.Kind.LOG);
        check("int", ParamSpec.parse("int 1 10").getKind() == ParamSpec.Kind.INT);
        check("negative numbers are allowed in uniform", ParamSpec.parse("uniform -1 1").getKind() == ParamSpec.Kind.UNIFORM);
    }

    private static void testErrors(){
        check("nothing at all", String.valueOf(messageOf("   ")).contains("nothing after the ="));
        check("unknown kind with a hint, got " + messageOf("unifrom 0 1"), String.valueOf(messageOf("unifrom 0 1")).contains("did you mean 'uniform'"));
        check("unknown kind without a hint", !String.valueOf(messageOf("zzzzzzzz 0 1")).contains("did you mean"));

        check("grid without values", String.valueOf(messageOf("grid")).contains("needs values"));
        check("grid with an empty value", String.valueOf(messageOf("grid a || b")).contains("empty value"));
        check("grid with a trailing |", String.valueOf(messageOf("grid a | b |")).contains("empty value"));

        check("range with 2 numbers", String.valueOf(messageOf("range 1 5")).contains("needs 3 numbers"));
        check("range with a step of 0", String.valueOf(messageOf("range 1 5 0")).contains("step"));
        check("range with a negative step", String.valueOf(messageOf("range 1 5 -1")).contains("step"));
        check("range backwards", String.valueOf(messageOf("range 5 1 1")).contains("starts at 5 but ends at 1"));
        check("range with too many values", String.valueOf(messageOf("range 0 1000000 1")).contains("at most"));
        check("range with a word", String.valueOf(messageOf("range 1 five 1")).contains("'five' is not a number"));

        check("uniform with 3 numbers", String.valueOf(messageOf("uniform 0 1 2")).contains("needs 2 numbers"));
        check("uniform lo = hi", String.valueOf(messageOf("uniform 1 1")).contains("lo < hi"));
        check("uniform backwards", String.valueOf(messageOf("uniform 2 1")).contains("lo < hi"));
        check("log with 0", String.valueOf(messageOf("log 0 1")).contains("positive"));
        check("log with negative", String.valueOf(messageOf("log -1 1")).contains("positive"));
        check("log backwards", String.valueOf(messageOf("log 1 0.5")).contains("lo < hi"));
        check("int with decimals", String.valueOf(messageOf("int 1 5.5")).contains("whole numbers"));
        check("int backwards", String.valueOf(messageOf("int 5 1")).contains("starts at 5 but ends at 1"));
        check("int too big", String.valueOf(messageOf("int 1 99999999999")).contains("up to"));
        check("numbers like 12f are not accepted", String.valueOf(messageOf("uniform 0 12f")).contains("'12f' is not a number"));
    }

    private static void testFiniteness(){
        check("grid is finite", ParamSpec.parse("grid a | b").isFinite());
        check("uniform is not finite", !ParamSpec.parse("uniform 0 1").isFinite());
        check("log is not finite", !ParamSpec.parse("log 1 2").isFinite());
        check("int is not finite", !ParamSpec.parse("int 1 2").isFinite());
        expectThrows("values of an endless kind", () -> ParamSpec.parse("uniform 0 1").values());
        expectThrows("size of an endless kind", () -> ParamSpec.parse("log 1 2").size());
    }

    private static void testUniformSampling(){
        ParamSpec spec = ParamSpec.parse("uniform 2 6");
        Random rng = new Random(1);
        double sum = 0;
        boolean inside = true;
        for(int i = 0; i < 4000; i++){
            double v = Double.parseDouble(spec.sample(rng));
            inside &= v >= 2 && v <= 6;
            sum += v;
        }
        check("all samples are inside the range", inside);
        check("the mean is near the middle, got " + sum / 4000, near(sum / 4000, 4.0, 0.1));
    }

    private static void testLogSampling(){
        ParamSpec spec = ParamSpec.parse("log 0.0001 0.1");
        Random rng = new Random(2);
        int below = 0;
        boolean inside = true;
        double[] values = new double[3000];
        for(int i = 0; i < values.length; i++){
            values[i] = Double.parseDouble(spec.sample(rng));
            inside &= values[i] >= 0.0001 * 0.999 && values[i] <= 0.1 * 1.001;
            if(values[i] < 0.01){
                below++;
            }
        }
        check("all samples are inside the range", inside);
        double share = below / 3000.0;
        check("about two thirds are below 0.01, got " + share, share > 0.62 && share < 0.71);

        Arrays.sort(values);
        double median = values[values.length / 2];
        check("the median is near the geometric mean 0.00316, got " + median, median > 0.0025 && median < 0.004);
    }

    private static void testIntSampling(){
        ParamSpec spec = ParamSpec.parse("int 1 5");
        Random rng = new Random(3);
        boolean[] seen = new boolean[7];
        boolean whole = true;
        for(int i = 0; i < 1000; i++){
            String text = spec.sample(rng);
            int v = Integer.parseInt(text);
            whole &= v >= 1 && v <= 5;
            seen[v] = true;
        }
        check("only whole numbers inside the range", whole);
        check("both ends are drawn", seen[1] && seen[5] && seen[3]);

        ParamSpec negative = ParamSpec.parse("int -2 2");
        boolean ok = true;
        for(int i = 0; i < 200; i++){
            int v = Integer.parseInt(negative.sample(rng));
            ok &= v >= -2 && v <= 2;
        }
        check("negative bounds", ok);
    }

    private static void testListSampling(){
        ParamSpec grid = ParamSpec.parse("grid a | b | c");
        Random rng = new Random(4);
        int[] counts = new int[3];
        for(int i = 0; i < 3000; i++){
            counts[grid.values().indexOf(grid.sample(rng))]++;
        }
        check("every value is drawn about equally often, got " + Arrays.toString(counts), counts[0] > 850 && counts[1] > 850 && counts[2] > 850);

        ParamSpec a = ParamSpec.parse("log 0.001 1");
        check("the same seed gives the same values", a.sample(new Random(9)).equals(a.sample(new Random(9))));

        ParamSpec range = ParamSpec.parse("range 10 30 10");
        check("a range is sampled from its values", range.values().contains(range.sample(new Random(5))));
    }

    private static void testFormat(){
        check("4 significant digits", ParamSpec.format(0.0031622776).equals("0.003162"));
        check("no useless zeros", ParamSpec.format(0.5).equals("0.5"));
        check("whole number", ParamSpec.format(100).equals("100"));
        check("zero", ParamSpec.format(0).equals("0"));
        check("rounding of big numbers", ParamSpec.format(123456).equals("123500"));
        check("no exponent", ParamSpec.format(0.0000001).equals("0.0000001"));
        check("negative", ParamSpec.format(-0.12345).equals("-0.1235") || ParamSpec.format(-0.12345).equals("-0.1234"));
        check("the text reads back as a number", near(Double.parseDouble(ParamSpec.format(0.0031622776)), 0.003162, 1e-12));
    }

    private static void testDescribe(){
        check("grid", ParamSpec.parse("grid 8 | 16").describe().equals("grid 8 | 16"));
        check("range", ParamSpec.parse("range 16 64 16").describe().equals("range 16 to 64 (4 values)"));
        check("uniform", ParamSpec.parse("uniform 0 0.4").describe().equals("uniform 0 0.4"));
        check("log", ParamSpec.parse("log 0.0001 0.1").describe().equals("log 0.0001 0.1"));
        check("int", ParamSpec.parse("int 1 10").describe().equals("int 1 10"));
    }
}
