package neuralforge.gui;

import neuralforge.training.TrainingHistory;
import java.awt.image.BufferedImage;
import static neuralforge.TestHelper.*;

public class TrainingCurvePanelTest{

    private static final int TRAIN = 0x1F6FEB;
    private static final int VALIDATION = 0xE8590C;

    public static void main(String[] args){
        System.setProperty("java.awt.headless", "true");

        testEmpty();
        testPositions();
        testOneEpoch();
        testHeights();
        testMetrics();
        testColours();
        testGapsAndBadValues();
        finish();
    }

    private static TrainingHistory history(int n, boolean withValidation){
        TrainingHistory history = new TrainingHistory(n);
        for(int i = 0; i < n; i++){
            double loss = 1.0 / (i + 1);
            double accuracy = 0.8 + 0.15 * i / Math.max(1, n - 1);
            double validationLoss = withValidation ? loss + 0.1 : Double.NaN;
            double validationAccuracy = withValidation ? accuracy - 0.05 : Double.NaN;
            history.record(loss, accuracy, validationLoss, validationAccuracy, 1.0, 0.1 / (i + 1));
        }
        return history;
    }

    private static TrainingCurvePanel panel(TrainingHistory history){
        TrainingCurvePanel panel = new TrainingCurvePanel();
        panel.setSize(600, 400);
        panel.setHistory(history);
        return panel;
    }

    private static void testEmpty(){
        TrainingCurvePanel panel = new TrainingCurvePanel();
        panel.setSize(600, 400);
        check("no epoch without a history", panel.epochAt(300) == -1);

        BufferedImage image = GuiTestHelper.paint(panel, 600, 400);
        check("the message is painted without errors", image.getWidth() == 600);

        panel.setMessage("nothing here");
        check("the message can be set", panel.getMessage().equals("nothing here"));
        GuiTestHelper.paint(panel, 600, 400);
        GuiTestHelper.paint(panel, 60, 40);
        check("the empty chart has no coloured line", GuiTestHelper.countColor(image, TRAIN) == 0);

        panel.setHistory(new TrainingHistory(3));
        check("a history without epochs also shows the message", panel.epochAt(300) == -1);
        GuiTestHelper.paint(panel, 600, 400);
    }

    private static void testPositions(){
        TrainingCurvePanel panel = panel(history(11, true));

        check("the first epoch is at the left edge", near(panel.xOf(0), 72, 1e-9));
        check("the last epoch is at the right edge", near(panel.xOf(10), 578, 1e-9));
        check("the middle epoch is in the middle", near(panel.xOf(5), 325, 1e-9));

        boolean reverse = true;
        for(int i = 0; i < 11; i++){
            if(panel.epochAt((int) Math.round(panel.xOf(i))) != i){
                reverse = false;
            }
        }
        check("epochAt finds every epoch again", reverse);

        check("nearest epoch", panel.epochAt((int) Math.round(panel.xOf(4)) + 10) == 4);

        check("far left is no epoch", panel.epochAt(10) == -1);
        check("far right is no epoch", panel.epochAt(599) == -1);
        check("a little outside still picks the edge epoch", panel.epochAt(66) == 0 && panel.epochAt(584) == 10);
    }

    private static void testOneEpoch(){
        TrainingCurvePanel panel = panel(history(1, true));
        check("one epoch is drawn in the middle", near(panel.xOf(0), 325, 1e-9));
        check("one epoch is found", panel.epochAt(300) == 0);
        panel.setHoverEpoch(0);
        BufferedImage image = GuiTestHelper.paint(panel, 600, 400);
        check("one epoch gets a visible point", GuiTestHelper.countColor(image, TRAIN) > 20);
    }

    private static void testHeights(){
        TrainingCurvePanel panel = panel(history(5, true));
        panel.setMetric(TrainingCurvePanel.Metric.LOSS);

        double low = panel.yOf(0.2);
        double high = panel.yOf(0.8);
        check("a larger value is higher up", high < low);
        check("zero is at the bottom of the plot area", near(panel.yOf(0.0), 350, 1e-9));
        check("the axis reaches above the largest value", panel.yOf(1.0) >= 46 - 1e-9);

        panel.setMetric(TrainingCurvePanel.Metric.ACCURACY);
        check("accuracy axis is zoomed", panel.yOf(80) - panel.yOf(95) > 100);
    }

    private static void testMetrics(){
        TrainingCurvePanel panel = panel(history(8, true));
        check("loss is shown first", panel.getMetric() == TrainingCurvePanel.Metric.LOSS);

        panel.setHoverEpoch(3);
        check("hover is set", panel.getHoverEpoch() == 3);
        panel.setMetric(TrainingCurvePanel.Metric.ACCURACY);
        check("changing the metric clears the hover", panel.getHoverEpoch() == -1);

        for(TrainingCurvePanel.Metric metric : TrainingCurvePanel.Metric.values()){
            panel.setMetric(metric);
            panel.setHoverEpoch(2);
            BufferedImage image = GuiTestHelper.paint(panel, 600, 400);
            check(metric.title() + " is painted", GuiTestHelper.countColor(image, 0xFFFFFF) > 1000);
            panel.setHoverEpoch(7);
            GuiTestHelper.paint(panel, 600, 400);
            GuiTestHelper.paint(panel, 120, 90);
        }

        TrainingCurvePanel many = panel(history(100, true));
        BufferedImage image = GuiTestHelper.paint(many, 600, 400);
        check("a long history is painted", GuiTestHelper.countColor(image, TRAIN) > 200);
    }

    private static void testColours(){
        TrainingCurvePanel with = panel(history(8, true));
        BufferedImage withImage = GuiTestHelper.paint(with, 600, 400);
        check("training line is painted", GuiTestHelper.countColor(withImage, TRAIN) > 200);
        check("validation line is painted", GuiTestHelper.countColor(withImage, VALIDATION) > 200);

        TrainingCurvePanel without = panel(history(8, false));
        BufferedImage withoutImage = GuiTestHelper.paint(without, 600, 400);
        check("no validation line without validation data", GuiTestHelper.countColor(withoutImage, VALIDATION) == 0);
        check("training line is still painted", GuiTestHelper.countColor(withoutImage, TRAIN) > 200);

        without.setMetric(TrainingCurvePanel.Metric.LEARNING_RATE);
        BufferedImage rate = GuiTestHelper.paint(without, 600, 400);
        check("learning rate line is green", GuiTestHelper.countColor(rate, 0x2E7D32) > 200);
        check("no training colour on the learning rate chart", GuiTestHelper.countColor(rate, TRAIN) == 0);
    }

    private static void testGapsAndBadValues(){
        TrainingHistory gap = new TrainingHistory(5);
        for(int i = 0; i < 5; i++){
            boolean missing = i == 2;
            gap.record(1.0 / (i + 1), 0.8 + 0.03 * i, missing ? Double.NaN : 1.2 / (i + 1), missing ? Double.NaN : 0.78 + 0.03 * i, 1.0);
        }
        TrainingCurvePanel panel = panel(gap);
        panel.setHoverEpoch(2);
        BufferedImage image = GuiTestHelper.paint(panel, 600, 400);
        check("a gap in the validation line is painted", GuiTestHelper.countColor(image, VALIDATION) > 100);

        TrainingHistory noRates = new TrainingHistory(3);
        for(int i = 0; i < 3; i++){
            noRates.record(0.5, 0.9, 0.6, 0.88, 1.0);
        }
        TrainingCurvePanel ratePanel = panel(noRates);
        ratePanel.setMetric(TrainingCurvePanel.Metric.LEARNING_RATE);
        BufferedImage rateImage = GuiTestHelper.paint(ratePanel, 600, 400);
        check("no learning rates: no line", GuiTestHelper.countColor(rateImage, 0x2E7D32) == 0);

        TrainingHistory broken = new TrainingHistory(3);
        for(int i = 0; i < 3; i++){
            broken.record(Double.NaN, Double.NaN, Double.NaN, Double.NaN, 1.0);
        }
        TrainingCurvePanel brokenPanel = panel(broken);
        GuiTestHelper.paint(brokenPanel, 600, 400);
        brokenPanel.setMetric(TrainingCurvePanel.Metric.ACCURACY);
        GuiTestHelper.paint(brokenPanel, 600, 400);
        check("an all-NaN history can be painted", true);

        TrainingHistory flat = new TrainingHistory(4);
        for(int i = 0; i < 4; i++){
            flat.record(0.5, 0.9, 0.5, 0.9, 1.0, 0.01);
        }
        TrainingCurvePanel flatPanel = panel(flat);
        GuiTestHelper.paint(flatPanel, 600, 400);
        flatPanel.setMetric(TrainingCurvePanel.Metric.ACCURACY);
        BufferedImage flatImage = GuiTestHelper.paint(flatPanel, 600, 400);
        check("a flat line is painted", GuiTestHelper.countColor(flatImage, TRAIN) > 100);
    }
}
