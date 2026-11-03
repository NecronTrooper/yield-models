    // CI-пайплайн: на каждый коммит собирает Docker-образ и прогоняет в нём unit-тесты.
// Образ в Docker Hub отправляется только при PUSH_IMAGE=true (нужны credentials 'dockerhub').
pipeline {
    agent any

    options {
        timeout(time: 40, unit: 'MINUTES')
        timestamps()
        buildDiscarder(logRotator(numToKeepStr: '20'))
    }

    triggers {
        // локальный Jenkins не принимает webhook из GitHub, поэтому опрашиваем репозиторий
        pollSCM('H/2 * * * *')
    }

    parameters {
        booleanParam(name: 'PUSH_IMAGE', defaultValue: false, description: 'Отправить образ в Docker Hub')
        string(name: 'DOCKERHUB_USER', defaultValue: '', description: 'Логин Docker Hub (для PUSH_IMAGE)')
    }

    environment {
        IMAGE = 'yield-models'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
                sh 'git log -1 --oneline'
            }
        }

        stage('Build image') {
            steps {
                sh 'docker build -t ${IMAGE}:${BUILD_NUMBER} -t ${IMAGE}:latest .'
            }
        }

        stage('Unit tests') {
            steps {
                // тесты идут внутри собранного образа; отчёт забираем docker cp,
                // потому что Jenkins сам работает в контейнере и общих томов с хостом нет
                sh '''
                    docker rm -f tests-${BUILD_NUMBER} 2>/dev/null || true
                    set +e
                    docker run --name tests-${BUILD_NUMBER} ${IMAGE}:${BUILD_NUMBER} \
                        python -m pytest --junitxml=/tmp/junit.xml
                    rc=$?
                    set -e
                    mkdir -p reports
                    docker cp tests-${BUILD_NUMBER}:/tmp/junit.xml reports/junit.xml || true
                    docker rm tests-${BUILD_NUMBER}
                    exit $rc
                '''
            }
            post {
                always {
                    junit allowEmptyResults: true, testResults: 'reports/junit.xml'
                }
            }
        }

        stage('Push to Docker Hub') {
            when { expression { return params.PUSH_IMAGE } }
            steps {
                withCredentials([usernamePassword(credentialsId: 'dockerhub',
                                                  usernameVariable: 'DH_USER',
                                                  passwordVariable: 'DH_PASS')]) {
                    sh '''
                        echo "$DH_PASS" | docker login -u "$DH_USER" --password-stdin
                        docker tag ${IMAGE}:${BUILD_NUMBER} $DH_USER/${IMAGE}:${BUILD_NUMBER}
                        docker tag ${IMAGE}:${BUILD_NUMBER} $DH_USER/${IMAGE}:latest
                        docker push $DH_USER/${IMAGE}:${BUILD_NUMBER}
                        docker push $DH_USER/${IMAGE}:latest
                        docker logout
                    '''
                }
            }
        }
    }

    post {
        success { echo 'Pipeline OK: образ собран, тесты прошли.' }
        failure { echo 'Pipeline FAILED: смотрите лог стадии.' }
    }
}
