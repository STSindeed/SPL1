package neuralforge.gui;

import neuralforge.activation.Softmax;
import neuralforge.layer.DenseLayer;
import neuralforge.math.Matrix;
import neuralforge.network.NeuralNetwork;
import java.awt.Dimension;
import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import java.awt.Graphics2D;
import static neuralforge.TestHelper.*;

public class DigitPanelTest{

    public static void main(String[] args){
        System.setProperty("java.awt.headless", "true");

        testPredictAndClear();
        testEmptyCanvas();
        testBarsAndPreview();
        testCentering();
        testLivePrediction();
        testLiveTimer();
        testCheckBoxes();
        testPainting();
        testErrors();
        finish();
    }

    private static DigitPanel panel(){
        DigitPanel panel = new DigitPanel(new DigitClassifier(DigitClassifierTest.pixelNetwork()), "test model");
        panel.setAutoCenter(false);
        panel.getBars().setAnimated(false);
        return panel;
    }

    private static DigitPanel bigPanel(){
        NeuralNetwork net = new NeuralNetwork();
        net.addLayer(new DenseLayer(new Matrix(784, 10), new Matrix(1, 10), new Softmax()));
        DigitPanel panel = new DigitPanel(new DigitClassifier(net), "blank model");
        panel.getBars().setAnimated(false);
        panel.setLive(false);
        return panel;
    }

    private static double[] previewPixels(DigitPanel panel){
        int side = panel.getPreview().side();
        double[] pixels = new double[side * side];
        for(int row = 0; row < side; row++){
            for(int col = 0; col < side; col++){
                pixels[row * side + col] = panel.getPreview().getPixel(row, col);
            }
        }
        return pixels;
    }

    private static void testPredictAndClear(){
        DigitPanel panel = panel();
        check("canvas has 4x4 cells", panel.getCanvas().size() == 4);
        check("starts with a question mark", panel.getDigitText().equals("?"));

        panel.getCanvas().stamp(3.5, 0.5);
        panel.predict();
        check("digit is shown", panel.getDigitText().equals("3"));
        check("confidence is shown", panel.getDetailText().contains("confidence"));
        check("runner-up is shown", panel.getDetailText().contains("next: digit"));

        panel.clear();
        check("clear empties the canvas", panel.getCanvas().isEmpty());
        check("clear resets the answer", panel.getDigitText().equals("?") && !panel.getDetailText().contains("confidence"));
    }

    private static void testEmptyCanvas(){
        DigitPanel panel = panel();
        panel.predict();
        check("nothing drawn", panel.getDigitText().equals("?") && panel.getDetailText().contains("Nothing drawn"));
    }

    private static void testBarsAndPreview(){
        DigitPanel panel = panel();
        check("one bar per digit", panel.getBars().rowCount() == 10);
        check("bars are empty at the start", panel.getBars().bestRow() == -1);

        panel.getCanvas().stamp(3.5, 0.5);
        panel.predict();
        check("the best bar is the answer", panel.getBars().bestRow() == 3);
        check("the bar has the confidence of the answer", panel.getBars().getTargetValues()[3] > 0.5);

        double sum = 0.0;
        for(double value : panel.getBars().getTargetValues()){
            sum += value;
        }
        check("the bars are the probabilities (sum 1)", near(sum, 1.0, 1e-9));

        check("preview shows the drawing", near(panel.getPreview().getPixel(0, 3), 1.0, 1e-9) && panel.getPreview().getPixel(3, 0) == 0.0);

        panel.clear();
        check("clear empties the bars", panel.getBars().bestRow() == -1);
        check("clear empties the preview", panel.getPreview().getPixel(0, 3) == 0.0);

        panel.predict();
        check("predicting nothing empties the bars", panel.getBars().bestRow() == -1);
    }

    private static void testCentering(){
        DigitPanel panel = bigPanel();
        check("auto-center is on by default", panel.isAutoCenter());

        panel.getCanvas().drawLine(2, 2, 10, 2);
        panel.getCanvas().drawLine(10, 2, 5, 12);

        panel.setAutoCenter(false);
        panel.predict();
        double[] raw = DigitCentering.centerOfMass(previewPixels(panel), 28);
        check("without centring the network sees the corner", raw[0] < 9.0 && raw[1] < 9.0);

        panel.setAutoCenter(true);
        panel.predict();
        double[] centred = DigitCentering.centerOfMass(previewPixels(panel), 28);
        check("with centring the network sees the middle (" + centred[0] + ", " + centred[1] + ")", near(centred[0], 14.0, 0.5) && near(centred[1], 14.0, 0.5));

        double[] drawn = DigitCentering.centerOfMass(panel.getCanvas().getPixels(), 28);
        check("the canvas keeps the drawing where it is", drawn[0] < 9.0);
    }

    private static void testLivePrediction(){
        DigitPanel panel = panel();
        check("live prediction is on by default", panel.isLive());
        check("the hint says the answer appears while drawing", panel.getDetailText().contains("while you draw"));

        DrawingPanel drawing = panel.getDrawing();

        GuiTestHelper.mouse(drawing, MouseEvent.MOUSE_PRESSED, 42, 6, MouseEvent.BUTTON1);
        check("a press starts the wait", panel.isLivePending());
        check("no answer yet while the wait runs", panel.getDigitText().equals("?"));

        GuiTestHelper.mouse(drawing, MouseEvent.MOUSE_RELEASED, 42, 6, MouseEvent.BUTTON1);
        check("releasing answers at once", panel.getDigitText().equals("3"));
        check("the wait is over after the answer", !panel.isLivePending());

        panel.clear();
        panel.setLive(false);
        check("the hint now says to press Predict", panel.getDetailText().contains("Press Predict"));
        GuiTestHelper.mouse(drawing, MouseEvent.MOUSE_PRESSED, 42, 6, MouseEvent.BUTTON1);
        GuiTestHelper.mouse(drawing, MouseEvent.MOUSE_RELEASED, 42, 6, MouseEvent.BUTTON1);
        check("no live answer when it is off", panel.getDigitText().equals("?") && !panel.isLivePending());
        panel.predict();
        check("Predict still works", panel.getDigitText().equals("3"));

        panel.clear();
        panel.getCanvas().stamp(1.5, 0.5);
        panel.setLive(true);
        check("switching live on answers at once", panel.getDigitText().equals("1"));
    }

    private static void testLiveTimer(){
        DigitPanel panel = panel();
        DrawingPanel drawing = panel.getDrawing();

        GuiTestHelper.mouse(drawing, MouseEvent.MOUSE_PRESSED, 42, 6, MouseEvent.BUTTON1);
        GuiTestHelper.mouse(drawing, MouseEvent.MOUSE_DRAGGED, 43, 6, MouseEvent.BUTTON1);
        boolean answered = GuiTestHelper.waitUntil(() -> !panel.getDigitText().equals("?"), 3000);
        check("the answer comes while the button is still down", answered && panel.getDigitText().equals("3"));
        check("the timer is done afterwards", !panel.isLivePending());

        panel.clear();
        GuiTestHelper.mouse(drawing, MouseEvent.MOUSE_PRESSED, 42, 6, MouseEvent.BUTTON1);
        panel.clear();
        check("clear stops the wait", !panel.isLivePending());
        GuiTestHelper.waitUntil(() -> false, 200);
        check("nothing is answered after clear", panel.getDigitText().equals("?"));
    }

    private static void testCheckBoxes(){
        DigitPanel panel = bigPanel();
        panel.getCanvas().drawLine(2, 2, 10, 2);
        panel.getCanvas().drawLine(10, 2, 5, 12);

        panel.setAutoCenter(false);
        check("a box does not start an answer", panel.getDigitText().equals("?") && panel.getPreview().getPixel(2, 2) == 0.0);

        panel.predict();
        double[] before = previewPixels(panel);

        panel.setAutoCenter(true);
        double[] after = previewPixels(panel);
        boolean changed = false;
        for(int i = 0; i < before.length; i++){
            if(before[i] != after[i]){
                changed = true;
            }
        }
        check("changing the box updates the answer", changed);
    }

    private static void testPainting(){
        DigitPanel panel = panel();
        panel.getCanvas().stamp(1.5, 1.5);
        panel.predict();

        Dimension size = panel.getPreferredSize();
        panel.setSize(size);
        panel.doLayout();
        BufferedImage image = new BufferedImage(size.width, size.height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = image.createGraphics();
        panel.printAll(g);
        g.dispose();
        check("panel has a size", size.width > 300 && size.height > 120);
    }

    private static void testErrors(){
        NeuralNetwork net = new NeuralNetwork();
        net.addLayer(new DenseLayer(new Matrix(10, 3), new Matrix(1, 3), new Softmax()));
        expectThrows("inputs that are not a square", () -> new DigitPanel(new DigitClassifier(net), "x"));
    }
}
