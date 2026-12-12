package neuralforge.gui;

import java.awt.image.BufferedImage;
import static neuralforge.TestHelper.*;

public class PicturePanelTest{

    public static void main(String[] args){
        System.setProperty("java.awt.headless", "true");

        testPixels();
        testPainting();
        testErrors();
        finish();
    }

    private static void testPixels(){
        PicturePanel panel = new PicturePanel(4, 5);
        check("side", panel.side() == 4);
        check("size on screen", panel.getPreferredSize().width == 20 && panel.getPreferredSize().height == 20);
        check("starts black", panel.getPixel(2, 2) == 0.0);

        double[] pixels = new double[16];
        pixels[1 * 4 + 2] = 1.0;
        pixels[3 * 4 + 0] = 0.5;
        pixels[0] = 7.0;
        pixels[15] = -3.0;
        panel.setPixels(pixels);

        check("white pixel", panel.getPixel(1, 2) == 1.0);
        check("grey pixel (stored in 256 levels)", near(panel.getPixel(3, 0), 0.5, 1.0 / 255));
        check("values above 1 are cut to 1", panel.getPixel(0, 0) == 1.0);
        check("values below 0 are cut to 0", panel.getPixel(3, 3) == 0.0);

        panel.clear();
        check("clear makes it black", panel.getPixel(1, 2) == 0.0 && panel.getPixel(0, 0) == 0.0);
    }

    private static void testPainting(){
        PicturePanel panel = new PicturePanel(4, 5);
        double[] pixels = new double[16];
        pixels[1 * 4 + 2] = 1.0;
        panel.setPixels(pixels);

        BufferedImage image = GuiTestHelper.paint(panel, 20, 20);

        check("the lit pixel is a white square", (image.getRGB(12, 7) & 0xFFFFFF) == 0xFFFFFF && (image.getRGB(10, 5) & 0xFFFFFF) == 0xFFFFFF
            && (image.getRGB(14, 9) & 0xFFFFFF) == 0xFFFFFF);
        check("a dark pixel stays black", (image.getRGB(2, 2) & 0xFFFFFF) == 0x000000);

        check("no blur at the edge", (image.getRGB(9, 7) & 0xFFFFFF) == 0x000000 && (image.getRGB(10, 7) & 0xFFFFFF) == 0xFFFFFF);
    }

    private static void testErrors(){
        PicturePanel panel = new PicturePanel(4, 5);
        expectThrows("wrong number of values", () -> panel.setPixels(new double[10]));
        expectThrows("pixel outside", () -> panel.getPixel(4, 0));
        expectThrows("zero side", () -> new PicturePanel(0, 5));
        expectThrows("zero zoom", () -> new PicturePanel(4, 0));
    }
}
