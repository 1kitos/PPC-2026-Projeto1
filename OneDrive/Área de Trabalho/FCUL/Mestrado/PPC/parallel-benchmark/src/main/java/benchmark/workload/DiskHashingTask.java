package benchmark.workload;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class DiskHashingTask implements Workload<String, String> {

    private final HashingTask hashingTask = new HashingTask();

    @Override
    public String process(String filePath) {
        try {
            String content = Files.readString(Path.of(filePath), StandardCharsets.UTF_8);
            return hashingTask.process(content);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}