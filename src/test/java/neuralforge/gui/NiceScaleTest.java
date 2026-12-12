package neuralforge.gui;

import java.util.Random;
import static neuralforge.TestHelper.*;

public class NiceScaleTest{

    public static void main(String[] args){
        testSimpleRanges();
        testLabels();
        testDataAlwaysFits();
        testSpacingIsNice();
        testFlatData();
        testErrors();
        finish();
    }

    private static void testSimpleRanges(){
        NiceScale unit = new NiceScale(0.0, 1.0, 6);
        check("0..1 spacing", near(unit.spacing(), 0.2, 1e-12));
        check("0..1 ticks", unit.ticks().length == 6);
        check("0..1 min and max", near(unit.min(), 0.0, 1e-12) && near(unit.max(), 1.0, 1e-12));

        NiceScale ugly = new NiceScale(0.0173, 0.9412, 6);
        check("ugly data: min", near(ugly.min(), 0.0, 1e-12));
        check("ugly data: max", near(ugly.max(), 1.0, 1e-12));

        NiceScale accuracy = new NiceScale(85.2, 99.5, 6);
        check("accuracy axis: from 85", near(accuracy.min(), 85.0, 1e-9));
        check("accuracy axis: to 100", near(accuracy.max(), 100.0, 1e-9));
        check("accuracy axis: spacing 5", near(accuracy.spacing(), 5.0, 1e-9));

        NiceScale big = new NiceScale(0, 12, 6);
        check("0..12 gets spacing 5", near(big.spacing(), 5.0, 1e-9));
        check("0..12 reaches 15", near(big.max(), 15.0, 1e-9));
    }

    private static void testLabels(){
        check("decimals for 0.2", new NiceScale(0, 1, 6).decimals() == 1);
        check("decimals for 0.02", new NiceScale(0, 0.1, 6).decimals() == 2);
        check("decimals for 5", new NiceScale(0, 12, 6).decimals() == 0);
        check("label with one decimal", new NiceScale(0, 1, 6).label(0.4).equals("0.4"));
        check("label with two decimals", new NiceScale(0, 0.1, 6).label(0.06).equals("0.06"));
        check("label without decimals", new NiceScale(0, 12, 6).label(10).equals("10"));

        check("tiny negative is written as zero", new NiceScale(0, 1, 6).label(-1e-17).equals("0.0"));
    }

    private static void testDataAlwaysFits(){
        Random rng = new Random(11);
        boolean fits = true;
        boolean fewEnough = true;
        for(int i = 0; i < 2000; i++){
            double a = (rng.nextDouble() - 0.3) * Math.pow(10, rng.nextInt(8) - 4);
            double b = a + rng.nextDouble() * Math.pow(10, rng.nextInt(8) - 4);
            int maxTicks = 3 + rng.nextInt(8);
            NiceScale scale = new NiceScale(a, b, maxTicks);
            if(scale.min() > a + 1e-9 * Math.abs(a) || scale.max() < b - 1e-9 * Math.abs(b)){
                fits = false;
            }
            if(scale.ticks().length > maxTicks){
                fewEnough = false;
            }
        }
        check("the axis always holds all the data", fits);
        check("there are never more ticks than allowed", fewEnough);
    }

    private static void testSpacingIsNice(){
        Random rng = new Random(5);
        boolean nice = true;
        for(int i = 0; i < 1000; i++){
            double a = rng.nextDouble() * 10;
            double b = a + 0.001 + rng.nextDouble() * Math.pow(10, rng.nextInt(6) - 2);
            double spacing = new NiceScale(a, b, 6).spacing();
            double mantissa = spacing / Math.pow(10, Math.floor(Math.log10(spacing)));
            if(!(near(mantissa, 1, 1e-6) || near(mantissa, 2, 1e-6) || near(mantissa, 5, 1e-6) || near(mantissa, 10, 1e-6))){
                nice = false;
            }
        }
        check("spacing is 1, 2 or 5 times a power of ten", nice);
    }

    private static void testFlatData(){
        NiceScale flat = new NiceScale(5.0, 5.0, 6);
        check("flat data: the value is inside", flat.min() <= 5.0 && flat.max() >= 5.0);
        check("flat data: there is a range", flat.max() > flat.min());

        NiceScale zero = new NiceScale(0.0, 0.0, 6);
        check("all zero: there is a range", zero.max() > zero.min());
        check("all zero: zero is inside", zero.min() <= 0.0 && zero.max() >= 0.0);
    }

    private static void testErrors(){
        expectThrows("min above max", () -> new NiceScale(2.0, 1.0, 6));
        expectThrows("NaN", () -> new NiceScale(Double.NaN, 1.0, 6));
        expectThrows("infinite", () -> new NiceScale(0.0, Double.POSITIVE_INFINITY, 6));
        expectThrows("one tick", () -> new NiceScale(0.0, 1.0, 1));
    }
}
