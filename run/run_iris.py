"""
IRIS Runner - Parallel execution script for IRIS storm model

Runs multiple instances of IRIS in parallel using multiprocessing to generate
synthetic tropical cyclone datasets.
"""
# %%
import os
from multiprocessing import Pool
import iris
import iris_input
import write_text_output

def run_iris_par(resDir, inputs, nEns, nYperEns, basins, nCores=16):
    """
    Run IRIS in parallel for multiple basins and ensembles.

    Parameters
    ----------
    resDir : str
        Output directory
    inputs : dict
        Model input parameter dictionary from iris_input.py
    nEns : int
        Number of ensembles to generate
    nYperEns : int
        Number of synthetic years per ensemble member
    basins : list
        List of basin codes to generate
    nCores : int
        Max number of cores to use in multiprocessing (default: 16)
    """
    irisArgs = []
    for basin in basins:
        print(basin)
        for i in range(nEns):
            print("dataset:", i)
            run_id = "{:04d}".format(i)
            results_path = resDir + "results-" + basin + "-" + run_id
            args = {
                "inputDat": inputs[basin],
                "result": results_path,
                "seed": i,
                "nY":nYperEns,
            }
            irisArgs.append(args)

    import time
    time_start = time.time()
    with Pool(nCores) as pool:
        _ = pool.map(iris.run_1arg, irisArgs)
    time_finish = time.time()
    runtime = time_finish - time_start
    print(f"Runtime: {runtime:.2f} seconds ({runtime/60:.2f} minutes)")


# ============ Define Run Parameters ============
basins = iris_input.BASINS  # Import basins from iris_input to avoid duplication
rStr = "r01"  # run version string

# fast test, 100y. ~2 mins on 16 cores.
nEns = 10 # number of ensembles
nYperEns = 10 # years per ensemble

# # recommended 10,000 year settings
# nEns = 100 # number of ensembles
# nYperEns = 100 # years per ensemble

runDesc = str(nEns) + "e-" + str(nYperEns) + "y"
resDir = "../out/" + rStr + "-" + runDesc+'/'
if not os.path.exists(resDir):
    os.makedirs(resDir)

# get input data and parameters from module
inputDats = iris_input.inputs

# run iris
run_iris_par(resDir, inputDats,nEns,nYperEns,basins)

#%% write text files from model output
outDir = '../out_txt/' + rStr + "-" + runDesc + '/'
nYperBlock=50 # number of years per output block
write_text_output.write(resDir,outDir,basins,nEns,nYperEns,nYperBlock)

