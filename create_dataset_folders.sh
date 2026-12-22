
if [[ -z "$1" ]]; then
  echo "Path is empty, you need to provide path to where the dataset should be created!"
  exit 1
fi
DATASET_PATH=$1
echo "Gonna create new dataset folders in '${DATASET_PATH}/nr_pong/phys', '${DATASET_PATH}/nr_pong/pix/randomized_grad/screenshots', '${DATASET_PATH}/nr_pong/pix/randomized_near_edges_grad/screenshots'. Agreed? y/n"
read USER_RESPONSE
echo "USER_RESPONSE='$USER_RESPONSE'"
if [[ $USER_RESPONSE = "y" ]]; then 
    mkdir -p ${DATASET_PATH}/nr_pong/phys
    mkdir -p ${DATASET_PATH}/nr_pong/pix/randomized_grad/screenshots
    mkdir -p ${DATASET_PATH}/nr_pong/pix/randomized_near_edges_grad/screenshots

    echo "Folders created. Now you can generate datasets by running:"
    echo "game/game.py --gradient --dataset_export_path=${DATASET_PATH}"
    echo "game/game.py --gradient-edge --dataset_export_path=${DATASET_PATH}"
    echo "game/game.py --phys --dataset_export_path=${DATASET_PATH}'"
else
    echo "Was expecting 'y' as response. Quitting"
fi
