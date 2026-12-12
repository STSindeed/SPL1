package neuralforge.gui;

import java.awt.image.BufferedImage;
import java.util.Arrays;
import static neuralforge.TestHelper.*;

public class ProbabilityBarsTest{

    public static void main(String[] args){
        System.setProperty("java.awt.headless", "true");

        testStart();
        testValues();
        testBestRow();
        testClear();
        testErrors();
        testSlide();
        testPainting();
        finish();
    }

    private static ProbabilityBars bars(int rows){
        ProbabilityBars bars = new ProbabilityBars(rows);
        bars.setAnimated(false);
        return bars;
    }

    private static void testStart(){
        ProbabilityBars bars = bars(10);
        check("row count", bars.rowCount() == 10);
        check("starts at zero", Arrays.equals(bars.getShownValues(), new double[10]));
        check("no best row before values", bars.bestRow() == -1);
        check("not moving", !bars.isMoving());
    }

    private static void testValues(){
        ProbabilityBars bars = bars(3);
        bars.setProbabilities(new double[]{0.1, 0.7, 0.2});

        check("target values", Arrays.equals(bars.getTargetValues(), new double[]{0.1, 0.7, 0.2}));
        check("shown values follow at once", Arrays.equals(bars.getShownValues(), new double[]{0.1, 0.7, 0.2}));

        bars.setProbabilities(new double[]{1.0000001, -0.0000001, 0.5});
        check("above 1 is cut", bars.getTargetValues()[0] == 1.0);
        check("below 0 is cut", bars.getTargetValues()[1] == 0.0);

        double[] copy = bars.getTargetValues();
        copy[2] = 0.0;
        check("target values are a copy", bars.getTargetValues()[2] == 0.5);
    }

    private static void testBestRow(){
        ProbabilityBars bars = bars(4);
        bars.setProbabilities(new double[]{0.1, 0.2, 0.6, 0.1});
        check("best row", bars.bestRow() == 2);

        bars.setProbabilities(new double[]{0.4, 0.4, 0.1, 0.1});
        check("a tie goes to the first row", bars.bestRow() == 0);
    }

    private static void testClear(){
        ProbabilityBars bars = bars(3);
        bars.setProbabilities(new double[]{0.1, 0.7, 0.2});
        bars.clear();
        check("clear: values are zero", Arrays.equals(bars.getShownValues(), new double[3]));
        check("clear: no best row", bars.bestRow() == -1);
    }

    private static void testErrors(){
        expectThrows("no rows", () -> new ProbabilityBars(0));
        ProbabilityBars bars = bars(3);
        expectThrows("wrong count", () -> bars.setProbabilities(new double[]{0.5, 0.5}));
        expectThrows("NaN", () -> bars.setProbabilities(new double[]{0.5, Double.NaN, 0.5}));
    }

    private static void testSlide(){
        ProbabilityBars bars = new ProbabilityBars(2);
        check("sliding is on by default", !bars.isMoving());

        bars.setProbabilities(new double[]{0.0, 1.0});
        check("a slide has started", bars.isMoving());
        check("the target is set at once", bars.getTargetValues()[1] == 1.0);

        boolean arrived = GuiTestHelper.waitUntil(() -> !bars.isMoving(), 3000);
        check("the slide ends", arrived);
        check("the bar is on its target", bars.getShownValues()[1] == 1.0 && bars.getShownValues()[0] == 0.0);

        bars.setProbabilities(new double[]{1.0, 0.0});
        bars.snap();
        check("snap stops the slide", !bars.isMoving());
        check("snap puts the bars on the target", bars.getShownValues()[0] == 1.0);
    }

    private static void testPainting(){
        ProbabilityBars bars = bars(10);
        bars.setProbabilities(new double[]{0.01, 0.01, 0.02, 0.9, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01});

        BufferedImage image = GuiTestHelper.paint(bars, 220, 240);
        int blue = GuiTestHelper.countColor(image, 0x1F6FEB);
        check("the best bar is painted (" + blue + " pixels)", blue > 500);

        bars.clear();
        BufferedImage empty = GuiTestHelper.paint(bars, 220, 240);
        check("an empty chart has no best bar", GuiTestHelper.countColor(empty, 0x1F6FEB) == 0);

        GuiTestHelper.paint(bars, 30, 30);
    }
}
