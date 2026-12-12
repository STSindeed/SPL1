package neuralforge.gui;

import javax.swing.JPanel;
import javax.swing.SwingUtilities;
import java.awt.Color;
import java.awt.Cursor;
import java.awt.Dimension;
import java.awt.Graphics;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;

public class DrawingPanel extends JPanel{

    private static final long serialVersionUID = 1L;

    private final PixelCanvas canvas;
    private final int cellSize;

    private double lastX;
    private double lastY;

    private boolean drawing = false;

    private Runnable strokeListener = DrawingPanel::doNothing;
    private Runnable releaseListener = DrawingPanel::doNothing;

    public DrawingPanel(PixelCanvas canvas, int cellSize){
        this.canvas = canvas;
        this.cellSize = cellSize;

        setPreferredSize(new Dimension(canvas.size() * cellSize, canvas.size() * cellSize));
        setBackground(Color.BLACK);
        setCursor(Cursor.getPredefinedCursor(Cursor.CROSSHAIR_CURSOR));

        MouseAdapter mouse = new MouseAdapter(){
            @Override
            public void mousePressed(MouseEvent e){
                if(!SwingUtilities.isLeftMouseButton(e)){
                    return;
                }
                drawing = true;
                lastX = toCells(e.getX());
                lastY = toCells(e.getY());

                canvas.stamp(lastX, lastY);
                repaint();
                strokeListener.run();
            }

            @Override
            public void mouseDragged(MouseEvent e){
                if(!SwingUtilities.isLeftMouseButton(e)){
                    return;
                }
                double x = toCells(e.getX());
                double y = toCells(e.getY());
                canvas.drawLine(lastX, lastY, x, y);
                lastX = x;
                lastY = y;
                repaint();
                strokeListener.run();
            }

            @Override
            public void mouseReleased(MouseEvent e){
                if(drawing){
                    drawing = false;
                    releaseListener.run();
                }
            }
        };
        addMouseListener(mouse);
        addMouseMotionListener(mouse);
    }

    public void setStrokeListener(Runnable listener){
        this.strokeListener = listener == null ? DrawingPanel::doNothing : listener;
    }

    public void setReleaseListener(Runnable listener){
        this.releaseListener = listener == null ? DrawingPanel::doNothing : listener;
    }

    private static void doNothing(){
    }

    public int getCellSize(){
        return cellSize;
    }

    private double toCells(int pixel){
        return (double) pixel / cellSize;
    }

    @Override
    protected void paintComponent(Graphics g){
        super.paintComponent(g);

        for(int row = 0; row < canvas.size(); row++){
            for(int col = 0; col < canvas.size(); col++){
                double value = canvas.get(row, col);

                if(value > 0.0){
                    int gray = (int) Math.round(255 * value);
                    g.setColor(new Color(gray, gray, gray));
                    g.fillRect(col * cellSize, row * cellSize, cellSize, cellSize);
                }
            }
        }
    }
}
