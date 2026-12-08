#!/bin/bash
# Checksum repo agent test that does not depend on the identity backend.
# The model uses the python backend, which ships in the server image.
#
# Phase 1: the config carries a wrong MD5, so the model must fail to load
#          with a mismatch error.
# Phase 2: the config carries the real MD5 of 1/model.py, so the model must
#          load and serve an inference request.

export CUDA_VISIBLE_DEVICES=0

CLIENT_LOG="./client.log"

SERVER=/opt/tritonserver/bin/tritonserver
SERVER_ARGS="--model-repository=`pwd`/models"
SERVER_LOG="./inference_server.log"
source ../common/util.sh

rm -fr *.log

RET=0

# Phase 1: wrong checksum must be rejected
run_server
if [ "$SERVER_PID" == "0" ]; then
    set +e
    grep "Mismatched MD5 hash for file 1/model.py" $SERVER_LOG
    if [ $? -ne 0 ]; then
        echo -e "\n***\n*** Failed. Expected error on mismatched MD5 hash\n***"
        cat $SERVER_LOG
        RET=1
    fi
    set -e
else
    echo -e "\n***\n*** Expected server to fail to start with a bad checksum\n***"
    cat $SERVER_LOG
    kill $SERVER_PID
    wait $SERVER_PID
    exit 1
fi

# Phase 2: correct checksum must load and serve
(cd models/py_identity && \
    model_hash=$(md5sum 1/model.py | cut -d' ' -f 1); sed -i "s/invalid_checksum/${model_hash}/" config.pbtxt
)

rm -fr *.log
run_server
if [ "$SERVER_PID" == "0" ]; then
    echo -e "\n***\n*** Failed to start $SERVER with a valid checksum\n***"
    cat $SERVER_LOG
    exit 1
fi

set +e
READY=$(curl -s -o /dev/null -w "%{http_code}" localhost:8000/v2/models/py_identity/ready)
INFER=$(curl -s -X POST localhost:8000/v2/models/py_identity/infer \
    -d '{"inputs":[{"name":"INPUT0","datatype":"INT32","shape":[3],"data":[1,2,3]}]}')
set -e

if [ "$READY" != "200" ]; then
    echo -e "\n***\n*** py_identity not ready (HTTP $READY)\n***"
    RET=1
fi
echo "$INFER" > $CLIENT_LOG
if ! echo "$INFER" | grep -q '"data":\[1,2,3\]'; then
    echo -e "\n***\n*** Unexpected inference response: $INFER\n***"
    RET=1
fi

kill $SERVER_PID
wait $SERVER_PID

if [ $RET -eq 0 ]; then
  echo -e "\n***\n*** Test Passed\n***"
else
    cat $SERVER_LOG
    cat $CLIENT_LOG
    echo -e "\n***\n*** Test FAILED\n***"
fi

exit $RET
