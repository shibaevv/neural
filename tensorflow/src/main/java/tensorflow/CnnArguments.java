package tensorflow;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;

@Getter
@AllArgsConstructor
@Builder
public class CnnArguments {

    public static final String DEFAULT_ARGS = "--storePath=store";
    public static final String ARGS_COMMENT =
            "\tstorePath: The path where the files containing the model state live.";

    /** The path where the files containing the model state live. */
    @Builder.Default
    private String storePath = "store";

}
