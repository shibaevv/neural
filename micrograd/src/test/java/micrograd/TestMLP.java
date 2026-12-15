package micrograd;

import java.io.IOException;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import lombok.extern.log4j.Log4j2;

@Log4j2
class TestMLP {

    private MicrogradArguments mArgs;

    @BeforeEach
    void init() {
        log.warn("Using default arguments:\n\t{}", MicrogradArguments.DEFAULT_ARGS);
        mArgs = MicrogradArguments.builder().build();
    }

    @Test
    void test() throws IOException {
        new Micrograd().run(mArgs);
   }

}
