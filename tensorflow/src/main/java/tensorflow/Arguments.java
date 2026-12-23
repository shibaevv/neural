package tensorflow;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;

@Getter
@AllArgsConstructor
@Builder
public class Arguments {

    public static final String DEFAULT_ARGS = "--nin=2 --n=100 --epochs=100 --learningRate=0.1 --storePath=model/variables/";
    public static final String ARGS_COMMENT =
            "\tnin: Number of input features." + 
            "\n\tn: Number of examples." +
            "\n\tepochs: Number of training epochs/steps." +
            "\n\tlearningRate: Learning Rate." +
            "\n\tstorePath: The path where the files containing the variables state live.";

    /** Number of input features. */
    @Builder.Default
    private int nin = 2;

    /** Number of examples. */
    @Builder.Default
    private int n = 100;

    /** Number of training epochs/steps. */
    @Builder.Default
    private int epochs = 100;

    /** Learning Rate. */
    @Builder.Default
    private float learningRate = 0.1f;

    /** The path where the files containing the variables state live. */
    @Builder.Default
    private String storePath = "model/variables/";

}
