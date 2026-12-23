source ../../.venv/bin/activate

sweep_id=$1
process_count=$2
experiments_per_process=$3
project_name=$4
script_name=$5

echo "Process count: $process_count, experiments per process: $experiments_per_process, sweep id: $sweep_id, project name: $project_name, script name: $script_name"

for (( i = 0; i < $process_count; i++ )); do
    echo "Starting $i. sweep process..."
    python3 $script_name $sweep_id $experiments_per_process $project_name &
done

wait # needs to be there, otherwise the script just starts the python background processes and then just ends, causing all the child processes (including background python ones) to quit with it