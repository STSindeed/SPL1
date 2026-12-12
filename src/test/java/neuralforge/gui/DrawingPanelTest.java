package neuralforge.gui;

import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import static neuralforge.TestHelper.*;

public class DrawingPanelTest{

    public static void main(String[] args){
        System.setProperty("java.awt.headless", "true");

        testStroke();
        testOtherButtons();
        testNoListeners();
        testPainting();
        finish();
    }

    private static void testStroke(){
        PixelCanvas canvas = new PixelCanvas(28);
        DrawingPanel panel = new DrawingPanel(canvas, 10);
        check("size on screen", panel.getPreferredSize().width == 280 && panel.getCellSize() == 10);

        int[] strokes = {0};
        int[] releases = {0};
        panel.setStrokeListener(() -> strokes[0]++);
        panel.setReleaseListener(() -> releases[0]++);

        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_PRESSED, 105, 105, MouseEvent.BUTTON1);
        check("a press draws a dot", canvas.get(10, 10) == 1.0);
        check("the stroke listener was called for the press", strokes[0] == 1);
        check("the release listener was not called yet", releases[0] == 0);

        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_DRAGGED, 205, 105, MouseEvent.BUTTON1);
        check("a drag draws a line without gaps", canvas.get(10, 15) == 1.0);
        check("a drag calls the stroke listener", strokes[0] == 2);

        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_RELEASED, 205, 105, MouseEvent.BUTTON1);
        check("the release listener was called once", releases[0] == 1);
        check("a release does not change the stroke count", strokes[0] == 2);

        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_RELEASED, 205, 105, MouseEvent.BUTTON1);
        check("a second release does nothing", releases[0] == 1);
    }

    private static void testOtherButtons(){
        PixelCanvas canvas = new PixelCanvas(28);
        DrawingPanel panel = new DrawingPanel(canvas, 10);
        int[] strokes = {0};
        int[] releases = {0};
        panel.setStrokeListener(() -> strokes[0]++);
        panel.setReleaseListener(() -> releases[0]++);

        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_PRESSED, 105, 105, MouseEvent.BUTTON3);
        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_DRAGGED, 155, 105, MouseEvent.BUTTON3);
        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_RELEASED, 155, 105, MouseEvent.BUTTON3);
        check("the right button does not draw", canvas.isEmpty());
        check("the right button calls no listener", strokes[0] == 0 && releases[0] == 0);
    }

    private static void testNoListeners(){
        PixelCanvas canvas = new PixelCanvas(28);
        DrawingPanel panel = new DrawingPanel(canvas, 10);

        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_PRESSED, 50, 50, MouseEvent.BUTTON1);
        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_RELEASED, 50, 50, MouseEvent.BUTTON1);
        panel.setStrokeListener(null);
        panel.setReleaseListener(null);
        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_PRESSED, 60, 60, MouseEvent.BUTTON1);
        GuiTestHelper.mouse(panel, MouseEvent.MOUSE_RELEASED, 60, 60, MouseEvent.BUTTON1);
        check("drawing works without listeners", !canvas.isEmpty());
    }

    private static void testPainting(){
        PixelCanvas canvas = new PixelCanvas(28);
        DrawingPanel panel = new DrawingPanel(canvas, 10);
        canvas.stamp(10.5, 10.5);

        BufferedImage image = GuiTestHelper.paint(panel, 280, 280);
        check("the middle of the dot is white", (image.getRGB(105, 105) & 0xFFFFFF) == 0xFFFFFF);
        check("a far away cell is black", (image.getRGB(250, 250) & 0xFFFFFF) == 0x000000);

        double grey = canvas.get(10, 11);
        int expected = (int) Math.round(255 * grey);
        int actual = image.getRGB(115, 105) & 0xFF;
        check("a grey cell is painted grey", grey > 0.0 && grey < 1.0 && actual == expected);
    }
}
