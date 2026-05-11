import numpy as np
import pandas as pd
from astropy.io import fits
from pysersic.results import plot_image
from pysersic import check_input_data
from pysersic.priors import autoprior
from pysersic import FitSingle
from pysersic.loss import student_t_loss
from jax.random import PRNGKey # Need to use a seed to start jax's random number generation
from pysersic.results import plot_residual
import pysersic as py
import matplotlib.pyplot as plt
import jax.numpy as jnp
import sys
np.set_printoptions(threshold=sys.maxsize)

data_path = '/Users/brownscholar/Desktop/Education/College Course Work/Fourth Year/Thesis/Research/Coding/Data/'

def open_extract(im_num,n,psfn,data_dir):
    '''
    a function to open and extract the data from the set of fits files needed 
    for morphological fitting by pysersic. which include: image, mask, uncertainty 
    or error, and psf

    PARAMETERS
    im_num: indetifying number in image file name
    n: index of the data you want to extract from the given files
    psfn: index of the data you want to extract from the given psf file
    data_dir: shared part of the file path to your data 

    RETURNS
    the extracted data from all give files as well as the mask data in two forms: 
    an inverted boolean array and the array data extracted in its original form.
    '''
    
    im = fits.open(f'{data_dir}COSMOS-Web Cutouts/sci/mosaic_nircam_f444w_COSMOS-Web_30mas_B4_v1.0_sci_small_5_{im_num}.fits',allow_pickle=True)
    mask = fits.open(f'{data_dir}COSMOS-Web Cutouts/segmaps/detection_chi2pos_SWLW_B4_segmap_v1.3_small_5_{im_num}.fits',allow_pickle=True)
    sig = fits.open(f'{data_dir}COSMOS-Web Cutouts/err/mosaic_nircam_f444w_COSMOS-Web_30mas_B4_v1.0_err_small_5_{im_num}.fits',allow_pickle=True)
    psf = fits.open(f'/{data_dir}generated_psf_4.98as.fits',allow_pickle=True)

    im_data = im[n].data
    mask_data = np.array(mask[n].data)
    mask_data_flip = np.invert(np.array(mask[n].data,dtype=bool))
    sig_data = sig[n].data
    psf_data = psf[psfn].data
    return im_data, mask_data_flip, sig_data, psf_data, mask_data #sm_psf_data

def fitting (im_data, mask_data, sig_data, psf_data, prof_type: str, loss_func=student_t_loss, sky = 'none'):
    '''
    Function to run fittting on a given fits file(s)

    PARAMETERS
    im_data: array - data array from given fits file
    mask_data: boolean array - indicator of target to fit
    sig_data: array - array of error or uncertianty values 
    psf_data: array - psf to calculate loss, same size as image
    prof_type: string - which fitting profile is to be used on the given target
    loss_func: func - name of loss function from Pysersic to run, default = student_t_loss
    sky: string-  sky type for fitting, default none
    
    RETURNS
    map_params: pysersic model fit of whole image
    map_params_lim: pysersic model fit of the middle 1/3 of the image
    '''

    prior = autoprior(image=im_data, profile_type=prof_type, mask=mask_data, sky_type=sky)
    fitter = FitSingle(data=im_data, rms=sig_data, mask=mask_data, psf=psf_data, prior=prior, loss_func=loss_func)
    map_params = fitter.find_MAP(rkey=PRNGKey(1000))

    prior_lim = autoprior(image=im_data[58:112,58:112], profile_type=prof_type, mask=mask_data[58:112,58:112], sky_type ='none')
    fitter_lim = FitSingle(data=im_data[58:112,58:112],rms=sig_data[58:112,58:112], mask=mask_data[58:112,58:112],psf=psf_data[58:112,58:112], prior=prior_lim,loss_func=student_t_loss)
    map_params_lim = fitter_lim.find_MAP(rkey=PRNGKey(1000))
    
    return map_params, map_params_lim

def running(num,data_dir):    
    '''
    a function to run the fitting function and sort the output into a dafaframe to be worked with elsewhere
    
    PARAMETERS
    num: total number of files to attempt to perform fitting on
    data_dir: shared part of file path to data

    RETURNS
    sps_results: the results of fitting a Sérsic+PSF profile to the data
    ds_results: the results of fitting a double-Sérsic profile to the data

    '''

    sps_results = pd.DataFrame({'image_num':[],'flux':[],'xc':[],
                                'yc':[],'r_eff':[],'ellip':[],
                                'theta':[], 'n':[],'f_ps':[],
                                'model':None,'res':None, 'red_chi2':[], 
                                'zoom_red_chi2':[],'chi2_ratio':[]})
   
    ds_results = pd.DataFrame({'image_num':[],'flux':[],'xc':[],
                               'yc':[], 'f_1':[],'theta':[],
                               'r_eff_1':[],'r_eff_2':[],
                               'ellip_1':[],'ellip_2':[],
                               'n_1':[],'n_2':[],'model':None,'res':None,
                               'red_chi2':[],'zoom_red_chi2':[],'chi2_ratio':[]})


    for i in range(num):
        try: 
            print(f'\nFitting: {i}')
            sci_data,mask_data_flip,err_data,psf_data,mask_data = open_extract(i,0,3,data_dir)

            spsmap = fitting(im_data=sci_data,mask_data=mask_data_flip,
                                    sig_data=err_data,psf_data=psf_data,
                                    prof_type='sersic_pointsource')
            
            dsmap = fitting(im_data=sci_data,mask_data=mask_data_flip,
                                sig_data=err_data,psf_data=psf_data,
                                prof_type='doublesersic')
            
            sps_1d_mod = np.ravel(spsmap['model'])
            ds_1d_mod = np.ravel(dsmap['model'])

            sps_res = sci_data-spsmap['model']
            ds_res = sci_data-dsmap['model']

            sps_1d_res = np.ravel(sps_res)
            ds_1d_res = np.ravel(ds_res)
            
            lim_N_eff = np.count_nonzero(mask_data[58:112,58:112])
            sps_dof = 8
            ds_dof = 11
            lim_sps_red_chi2 = (np.sum(((np.ma.array(sps_res[58:112,58:112], mask=mask_data_flip[58:112,58:112])) / np.ma.array(err_data[58:112,58:112], mask=mask_data_flip[58:112,58:112]))**2))/ (lim_N_eff - sps_dof)
            lim_ds_red_chi2 = (np.sum(((np.ma.array(ds_res[58:112,58:112], mask=mask_data_flip[58:112,58:112])) / np.ma.array(err_data[58:112,58:112], mask=mask_data_flip[58:112,58:112]))**2))/ (lim_N_eff - ds_dof)
           

            N_eff = np.count_nonzero(mask_data)
            sps_red_chi2 = (np.sum(((np.ma.array(sps_res, mask=mask_data_flip)) / np.ma.array(err_data, mask=mask_data_flip))**2))/ (N_eff - sps_dof)
            ds_red_chi2 = (np.sum(((np.ma.array(ds_res, mask=mask_data_flip)) / np.ma.array(err_data, mask=mask_data_flip))**2))/ (N_eff - ds_dof)
           
            sps_results.loc[i,'image_num'] = i
            sps_results.loc[i,'flux'] = spsmap['flux']
            sps_results.loc[i,'xc'] = spsmap['xc']
            sps_results.loc[i,'yc'] = spsmap['yc']
            sps_results.loc[i,'r_eff'] = spsmap['r_eff']
            sps_results.loc[i,'ellip'] = spsmap['ellip']
            sps_results.loc[i,'theta'] = spsmap['theta']
            sps_results.loc[i,'n'] = spsmap['n']
            sps_results.loc[i,'f_ps'] = spsmap['f_ps']
            sps_results.at[i,'model'] = sps_1d_mod
            sps_results.at[i,'res'] = sps_1d_res
            sps_results.loc[i,'red_chi2'] = sps_red_chi2
            sps_results.loc[i,'zoom_red_chi2'] = lim_sps_red_chi2
            sps_results.loc[i,'chi2_ratio'] = lim_sps_red_chi2/sps_red_chi2

            ds_results.loc[i,'image_num'] = i
            ds_results.loc[i,'flux'] = dsmap['flux']
            ds_results.loc[i,'xc'] = dsmap['xc']
            ds_results.loc[i,'yc'] = dsmap['yc']
            ds_results.loc[i,'f_1'] = dsmap['f_1']
            ds_results.loc[i,'r_eff_1'] = dsmap['r_eff_1']
            ds_results.loc[i,'r_eff_2'] = dsmap['r_eff_2']
            ds_results.loc[i,'ellip_1'] = dsmap['ellip_1']
            ds_results.loc[i,'ellip_2'] = dsmap['ellip_2']
            ds_results.loc[i,'theta'] = dsmap['theta']
            ds_results.loc[i,'n_1'] = dsmap['n_1']
            ds_results.loc[i,'n_2'] = dsmap['n_2']
            ds_results.at[i,'model'] = ds_1d_mod
            ds_results.at[i,'res'] = ds_1d_res
            ds_results.loc[i,'red_chi2'] = ds_red_chi2
            ds_results.loc[i,'zoom_red_chi2'] = lim_ds_red_chi2
            ds_results.loc[i,'chi2_ratio'] = lim_ds_red_chi2/ds_red_chi2

        except:
            print(f'Error at: {i}!')
    sps_results = sps_results.reset_index()
    ds_results = ds_results.reset_index()
    
    ds_results['image_num'] = ds_results['index']
    sps_results['image_num'] = ds_results['index']

    return sps_results.drop('index', axis=1),ds_results.drop('index',axis=1)

spsresults, dsresults = running(908,data_path)

spsresults.to_csv('Data/pysersic_results/sps_results_maskedchi2.csv')
dsresults.to_csv('Data/pysersic_results/ds_results_maskedchi2.csv')