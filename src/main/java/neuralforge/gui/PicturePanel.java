package neuralforge.gui;

import javax.swing.JComponent;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.Graphics;
import java.awt.image.BufferedImage;

public class PicturePanel extends JComponent{

    private static final long serialVersionUID = 1L;

    private final int side;
    private final int zoom;

    private final BufferedImage image;

    public PicturePanel(int side, int zoom){
        if(side <= 0 || zoom <= 0){
            throw new IllegalArgumentException("side and zoom must be positive, got " + side + " and " + zoom);
        }
        this.side = side;
        this.zoom = zoom;
        this.image = new BufferedImage(side, side, BufferedImage.TYPE_BYTE_GRAY);
        setPreferredSize(new Dimension(side * zoom, side * zoom));
    }

    public int side(){
        return side;
    }

    public void setPixels(double[] pixels){
        if(pixels.length != side * side){
            throw new IllegalArgumentException("expected " + side * side + " values but got " + pixels.length);
        }
        for(int row = 0; row < side; row++){
            for(int col = 0; col < side; col++){
                double value = Math.max(0.0, Math.min(1.0, pixels[row * side + col]));
                image.getRaster().setSample(col, row, 0, (int) Math.round(255 * value));
            }
        }
        repaint();
    }

    public void clear(){
        for(int row = 0; row < side; row++){
            for(int col = 0; col < side; col++){
                image.getRaster().setSample(col, row, 0, 0);
            }
        }
        repaint();
    }

    public double getPixel(int row, int col){
        if(row < 0 || row >= side || col < 0 || col >= side){
            throw new IndexOutOfBoundsException("pixel (" + row + ", " + col + ") is outside the " + side + "x" + side + " picture");
        }
        return image.getRaster().getSample(col, row, 0) / 255.0;
    }

    @Override
    protected void paintComponent(Graphics g){
        g.setColor(Color.BLACK);
        g.fillRect(0, 0, getWidth(), getHeight());

        g.drawImage(image, 0, 0, getWidth(), getHeight(), null);
    }
}
