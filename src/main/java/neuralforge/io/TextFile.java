package neuralforge.io;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;

public final class TextFile{

    private TextFile(){
    }

    public static void write(String path, String text){
        Path target = Paths.get(path);
        Path temp = Paths.get(path + ".tmp");
        try{
            Path folder = target.toAbsolutePath().getParent();
            if(folder != null){
                Files.createDirectories(folder);
            }
            Files.write(temp, text.getBytes(StandardCharsets.UTF_8));
            Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING);
        }catch(IOException e){
            try{
                Files.deleteIfExists(temp);
            }catch(IOException ignored){
            }
            throw new UncheckedIOException("could not write " + path + ": " + e.getMessage(), e);
        }
    }
}
