FROM eclipse-temurin:26-jre-alpine

LABEL Maintainer="Valeri Chibaev <shibaev.valera@gmail.com>"

#USER root
RUN echo $(cat /etc/os-release)
# fix vulnerabilities
#RUN apk update && apk clean all

#RUN apk add efs-utils
#RUN systemctl enable --now amazon-ecs-volume-plugin

ARG tag
RUN echo "tag="$(tag)
ENV TAG=${tag:-TBD}
RUN echo "TAG=$TAG"

# timezone
ARG tz
ENV TZ=${tz:-UTC}
RUN echo $TZ
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone
RUN echo "date="$(date)

RUN addgroup -S -g 1001 totemsoft && adduser -S admin -G totemsoft -u 1001 -s/sbin/nologin
USER admin:totemsoft

WORKDIR /app
ARG JAR_FILE=./$TAG/target/*.jar
COPY ${JAR_FILE} $TAG.jar

RUN mkdir -p ./logs

ENTRYPOINT ["java", "-jar", "$TAG.jar"]
