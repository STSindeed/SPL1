package neuralforge.gui;

import javax.swing.JComponent;
import javax.swing.SwingUtilities;
import java.awt.Dimension;
import java.awt.Graphics2D;
import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import java.util.function.BooleanSupplier;

public class GuiTestHelper{

    private GuiTestHelper(){
    }

    public static BufferedImage paint(JComponent component, int width, int height){
        component.setSize(new Dimension(width, height));
        component.doLayout();
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = image.createGraphics();
        component.printAll(g);
        g.dispose();
        return image;
    }

    public static int countColor(BufferedImage image, int rgb){
        int count = 0;
        for(int y = 0; y < image.getHeight(); y++){
            for(int x = 0; x < image.getWidth(); x++){
                if((image.getRGB(x, y) & 0xFFFFFF) == rgb){
                    count++;
                }
            }
        }
        return count;
    }

    public static void mouse(JComponent target, int id, int x, int y, int button){
        int modifiers = 0;
        if(button == MouseEvent.BUTTON1 && id != MouseEvent.MOUSE_RELEASED){
            modifiers = java.awt.event.InputEvent.BUTTON1_DOWN_MASK;
        }else if(button == MouseEvent.BUTTON3 && id != MouseEvent.MOUSE_RELEASED){
            modifiers = java.awt.event.InputEvent.BUTTON3_DOWN_MASK;
        }
        target.dispatchEvent(new MouseEvent(target, id, System.currentTimeMillis(), modifiers, x, y, 1, false, button));
    }

    public static boolean waitUntil(BooleanSupplier condition, long milliseconds){
        long end = System.currentTimeMillis() + milliseconds;
        while(System.currentTimeMillis() < end){
            flush();
            if(condition.getAsBoolean()){
                return true;
            }
            try{
                Thread.sleep(10);
            }catch(InterruptedException e){
                Thread.currentThread().interrupt();
                return false;
            }
        }
        flush();
        return condition.getAsBoolean();
    }

    public static void flush(){
        try{
            SwingUtilities.invokeAndWait(() -> {
            });
        }catch(Exception e){
            throw new IllegalStateException("could not wait for the event thread", e);
        }
    }
}
