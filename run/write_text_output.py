"""
IRIS Text Output Writer

Converts IRIS numpy binary output files to text format with one timestep per line.
"""
# %%
import os
import numpy as np

# Output format configuration
SEP = ' '  # Column separator
EXT = '.txt'  # File extension

def write_tcs_ens(fid, tcs_ens, basin, tcID, year_num):
    """
    Write tropical cyclone ensemble data to file.

    Parameters
    ----------
    fid : file object
        File to write to
    tcs_ens : list
        Ensemble of TC data
    basin : str
        Basin code
    tcID : int
        Starting TC ID
    year_num : int
        Starting year number

    Returns
    -------
    tuple : (tcID, year_num) updated IDs
    """
    for tcs_years in tcs_ens:
        for tcs_year in tcs_years:
            for tc_num, tc in enumerate(tcs_year):
                nt = len(tc['lon'])
                for i in range(nt):
                    print(tcID, basin, year_num, tc_num, tc['month'], i,
                          tc['lon'][i], tc['lat'][i], tc['vmax'][i], tc['pmin'][i],
                          tc['rmw'][i], tc['r18'][i], file=fid, sep=SEP)
                tcID += 1
            year_num += 1
    return tcID, year_num

def write(inpathbase, outpathbase, bstrs, nEns, nYperEns, nYperBlock):
    """
    Convert IRIS numpy output to text format.

    Parameters
    ----------
    inpathbase : str
        Input directory containing .npy files
    outpathbase : str
        Output directory for text files
    bstrs : list
        Basin code strings
    nEns : int
        Number of simulation ensembles
    nYperEns : int
        Number of years per ensemble
    nYperBlock : int
        Number of years per output block
    """
    if not os.path.exists(outpathbase):
        os.makedirs(outpathbase)

    nY = nYperEns * nEns  # total number of simulated years
    nBlocks = nY // nYperBlock  # number of output blocks
    nEnsPerBlock = nEns // nBlocks
    
    outfnamebase = 'IRIS_'
    headStr = ['#tcid', 'basin', 'year', 'tc', 'month', 'timestep',
               'lon', 'lat', 'vmax', 'pmin', 'rmw', 'r18']

    tcID = 0  # global tc index, spanning all basins and blocks
    for bx in range(len(bstrs)):
        year_num = 0  # reset year number to 0 for each basin
        print()
        fnamebase = f'results-{bstrs[bx]}-'
        print(fnamebase)
        for xBlock in range(nBlocks):
            print(f'Block #{xBlock}')

            outfname = f'{outfnamebase}{bstrs[bx]}_{nYperBlock}Y_n{xBlock}{EXT}'
            outpath = outpathbase + outfname

            # read iris out npy
            tcs_ens = []
            for xEns in range(xBlock * nEnsPerBlock, (xBlock + 1) * nEnsPerBlock):
                fnum = f"{xEns:04d}"
                fname = fnamebase + fnum + '.npy'
                path = inpathbase + fname
                res = np.load(path, allow_pickle=True).item()
                tcs_ens.append(res['tcs'])

            # write txt block
            with open(outpath, 'w') as fid:
                print(*headStr, file=fid, sep=SEP)
                tcID, year_num = write_tcs_ens(fid, tcs_ens, bstrs[bx], tcID, year_num)

