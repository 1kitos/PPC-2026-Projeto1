package benchmark.workload;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

public class JsonParsingTask implements Workload<String, Integer> {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    @Override
    public Integer process(String json) {
        try {
            JsonNode root = MAPPER.readTree(json);

            return root.size();

        } catch (Exception e) {
            throw new IllegalArgumentException("Invalid JSON input", e);
        }
    }
}
