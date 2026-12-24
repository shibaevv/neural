package micrograd;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;

@Getter
@AllArgsConstructor
@Builder
public class Arguments {

    public static final String DEFAULT_ARGS = "--nin=2 --n=100 --epochs=100 --learningRate=0.1 --nouts=16 --nouts=16 --nouts=1";
    public static final String ARGS_COMMENT =
            "\tnin: Number of input features." + 
            "\n\tn: Number of samples." +
            "\n\tepochs: Number of training epochs/steps." +
            "\n\tlearningRate: Learning Rate." +
            "\n\tnouts: Number of MLP outs (both hidden and output).";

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
    private float learningRate = 0.1F;

    /** Number of MLP outs */
    @Builder.Default
    private int[] nouts = new int[] {16, 16, 1};

}
