# TensorFlow


## Run commands
<details>
<summary>Click to expand</summary>

    java -XshowSettings:properties -version 2>&1 | grep os.arch
        os.arch = x86_64

    cd tensorflow
    ../mvnw spring-boot:run
    ../mvnw spring-boot:run -Dspring-boot.run.arguments="--nin=3 --n=100 --epochs=100 --learningRate=0.1 --nouts=16 --nouts=16 --nouts=1"

    docker pull totemsoft/tensorflow-graalvm:latest
    docker run totemsoft/tensorflow-graalvm:latest

</details>

## References
* [TensorFlow guide](https://www.tensorflow.org/guide)
* [TensorFlow for Java](https://github.com/tensorflow/java)
* [TensorFlow Java Examples](https://github.com/tensorflow/java-models)
* [Install TensorFlow Java](https://tensorflow.github.io/java/install/)
