package neuralforge;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Random;

public final class TestCsv{

    private TestCsv(){
    }

    public static Path tempDir(){
        try{
            Path dir = Files.createTempDirectory("neuralforge");
            dir.toFile().deleteOnExit();
            return dir;
        }catch(IOException e){
            throw new UncheckedIOException(e);
        }
    }

    public static String write(Path dir, String name, String content){
        try{
            Path file = dir.resolve(name);
            Files.write(file, content.getBytes(StandardCharsets.UTF_8));
            return file.toString();
        }catch(IOException e){
            throw new UncheckedIOException(e);
        }
    }

    public static String read(String path){
        try{
            return new String(Files.readAllBytes(java.nio.file.Paths.get(path)), StandardCharsets.UTF_8);
        }catch(IOException e){
            throw new UncheckedIOException(e);
        }
    }

    public static String learnable(int rows, long seed){
        Random rng = new Random(seed);
        String[] colors = {"red", "blue", "green"};
        StringBuilder sb = new StringBuilder("x,color,id,label\n");
        for(int i = 0; i < rows; i++){
            double x = rng.nextGaussian() * 2;
            String color = colors[rng.nextInt(3)];
            double score = x + (color.equals("red") ? 2.5 : color.equals("blue") ? -2.5 : 0.0);
            String xText = rng.nextDouble() < 0.08 ? "NA" : String.format(Locale.US, "%.3f", x);
            sb.append(xText).append(",").append(color).append(",").append(i + 1).append(",").append(score > 0 ? "pos" : "neg").append("\n");
        }
        return sb.toString();
    }

    public static class Capture{

        private final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        private final PrintStream stream;

        public Capture(){
            try{
                stream = new PrintStream(bytes, true, "UTF-8");
            }catch(java.io.UnsupportedEncodingException e){
                throw new IllegalStateException(e);
            }
        }

        public PrintStream stream(){
            return stream;
        }

        public String text(){
            stream.flush();
            return new String(bytes.toByteArray(), StandardCharsets.UTF_8);
        }
    }
}
