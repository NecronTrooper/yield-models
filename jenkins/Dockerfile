# Jenkins с установленным docker CLI: сборки используют Docker хоста через смонтированный сокет.
FROM jenkins/jenkins:lts-jdk21

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends docker-cli git \
    && rm -rf /var/lib/apt/lists/*
USER jenkins

RUN jenkins-plugin-cli --plugins workflow-aggregator git junit credentials-binding timestamper
