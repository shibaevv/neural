# micrograd


## Run commands
<details>
<summary>Click to expand</summary>

    cd micrograd
    ../mvnw spring-boot:run
    ../mvnw spring-boot:run -Dspring-boot.run.arguments="--nin=3 --n=100 --epochs=100 --learningRate=0.1 --nouts=16 --nouts=16 --nouts=1"

    docker pull totemsoft/micrograd-graalvm:latest
    docker run totemsoft/micrograd-graalvm:latest

</details>

## References
* [micrograd in Python](https://github.com/karpathy/micrograd)
* [Micrograd in Java](https://github.com/aneeshpen/Micrograd-in-java)
* [ReLU Activation Function in Deep Learning](https://www.geeksforgeeks.org/deep-learning/relu-activation-function-in-deep-learning/)
