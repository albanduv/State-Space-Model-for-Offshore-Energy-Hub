# -*- coding: utf-8 -*-
"""
Created on Tue Oct  1 15:41:59 2024

@author: ajdu
"""
import numpy as np
import matplotlib.pyplot as plt

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.cm as cm

EIG_COL = '#3a32a8'

W = 16
H = 9

LW = 3
FS = 25
LS = 20

SAVE = False # save figures

TOL = 1e-4

def plot_damping(eig_mat, xvals, xlabel='Value', title='', color='#3a32a8', ylims=(-0.1,40)):
    fig = plt.figure(figsize=(W,H))

    for e_val in eig_mat:
        sigma = np.real(e_val)
        omega = np.abs(np.imag(e_val))

        damping = np.divide(-sigma, np.sqrt(sigma**2+omega**2),
                            out=np.zeros_like(sigma),
                            where=abs(sigma)!=0)

        # if damping < 0.5 and damping > 0:print(sigma)
        if np.any(abs(e_val)>TOL) and np.any(omega>0): # and abs(damping[0]-damping[-1])>1e-4
            ind0 = np.flatnonzero(np.logical_or(e_val==0j, omega==0))
            # ind1 = np.flatnonzero(omega==0)

            # dmp = np.delete(damping, ind0)
            # val = np.delete(xvals, ind0)

            # dmp = np.delete(dmp, ind1)
            # val = np.delete(val, ind1)

            # plt.scatter(val, dmp*100, color=color, linewidth=3)
            plt.scatter(xvals, damping*100, color=color, linewidth=3)

    if not np.iterable(xvals) or xvals[0]==xvals[-1]:
        plt.xlim((xvals*0.8, xvals*1.1))
    else:
        plt.xlim((xvals[0], xvals[-1]))
    plt.ylim(ylims)
    plt.grid()


    plt.ylabel('Damping ratio (%)', fontsize = 20)
    plt.xlabel(xlabel, fontsize = 20)
    plt.title(title, fontsize = 20)
    plt.tick_params(labelsize=15)

    plt.tight_layout()

    if SAVE:
        fig.savefig('figs/eigenvals/{:s}/{:s}.png'.format('Damp', title))
        
    return
        


def plot_eigenvalues(eig_vals, title='', color='#3a32a8', xlims=(-60,10), ylims=(-100,100), l0=None, lw=10, fig=None, label=None, number=False, SAVE=False):
    if fig is None:
        # fig = plt.figure(figsize=(W,H))
        fig,ax=plt.subplots(figsize=(W,H))
        # plt.title(title, fontsize = FS)
    else:
        plt.figure(fig, figsize=(W,H))

    if eig_vals.ndim == 1:
        eig_vals = np.expand_dims(eig_vals,1)

    if l0 is not None:
        vals = l0[np.flatnonzero(abs(l0)>TOL)]
        plt.scatter(vals.real, vals.imag, color=color, linewidth=lw,label=label)
        if number:
            for i, val in enumerate(l0):
                if abs(val)>TOL:
                    plt.annotate(i, (val.real, val.imag),fontsize=20)
    else:
        vals = eig_vals[:,0][np.flatnonzero(abs(eig_vals[:,0])>TOL)]
        
        if number:
            for i, val in enumerate(eig_vals[:,0]):
                if abs(val)>TOL:
                    plt.annotate(i, (val.real, val.imag),fontsize=20)
        else:
            plt.scatter(vals.real, vals.imag, color=color, linewidth=lw,label=label)

    if eig_vals.shape[1] > 1:
        x_vals = []
        y_vals = []
        for n, e_val in enumerate(eig_vals):
            # break
            ind0 = np.where(abs(e_val)<=TOL) # don't plot zeros
            e_val = np.delete(e_val,ind0)
            if any(abs(e_val)>TOL):
                x_vals.extend(e_val.real.tolist())
                y_vals.extend(e_val.imag.tolist())
                # plt.scatter(e_val.real, e_val.imag, color=color, linewidth=lw/10)
                # if number:
                #     for i, txt in enumerate(e_val):
                #         plt.annotate(n, (e_val[i].real, e_val[i].imag),fontsize=20)
        plt.scatter(x_vals, y_vals, color=color, linewidth=lw/10)    
        x_vals = []
        y_vals = []
        for i, e_val in enumerate(eig_vals[:,-1]):
            
            if abs(e_val)>TOL:
                x_vals.append(e_val.real)
                y_vals.append(e_val.imag)
                
                if number:
                    # for i, txt in enumerate(e_val):
                    plt.annotate(i, (e_val.real, e_val.imag),fontsize=20)
        plt.scatter(x_vals, y_vals, color=color, marker='x', linewidth=lw)

    plt.vlines(0, -np.max(np.imag(eig_vals)), np.max(np.imag(eig_vals)), 'k')

    # plt.xlim(xlims)
    # plt.ylim(ylims)
    
    # import matplotlib.pyplot as plt
    
    # import sys
    # fig,ax=plt.subplots()
    
    #Spacing between each line
    # intervals = float(sys.argv[1])
    
    # loc1 = plticker.MultipleLocator(base=10)
    # loc2 = plticker.MultipleLocator(base=100)
    # ax.xaxis.set_major_locator(loc1)
    # ax.yaxis.set_major_locator(loc2)
    
    # Add the grid
    # ax.grid(which='major', axis='both', linestyle='-')

    plt.grid()

    plt.ylabel('imag',fontsize = FS)
    plt.xlabel('real',fontsize = FS)

    plt.tick_params(labelsize = LS)

    if label is not None:
        plt.legend(fontsize = FS)

    plt.tight_layout()

    if SAVE:
        def remove_nonvisible_on_screen(ax=None):
            ''' 
            Input
            -----
            ax: matplotlib axe
            l: line number
            '''
        
            if ax is None:
                ax=plt.gca()
            collections = list(ax.collections)
            
            xmin, xmax = ax.xaxis.get_view_interval()
            ymin, ymax = ax.yaxis.get_view_interval()
            # xvis = []
            # yvis = []
            for col in collections:
                # break
                if type(col) is  mpl.collections.PathCollection: 
                    xy = np.array(col.get_offsets().data)
                    xdata = xy[:,0]
                    ydata = xy[:,1]
                    
                    vis = (xdata>=xmin) & (xdata<=xmax) & (ydata>=ymin) & (ydata<=ymax)
                    # xvis.extend(xdata[(xdata>=xmin) & (xdata<=xmax) & (ydata>=ymin) & (ydata<=ymax)])
                    # yvis.extend(ydata[(xdata>=xmin) & (xdata<=xmax) & (ydata>=ymin) & (ydata<=ymax)])
                    # xvis = xdata[(xdata>=xmin) & (xdata<=xmax) & (ydata>=ymin) & (ydata<=ymax)]
                    # yvis = ydata[(xdata>=xmin) & (xdata<=xmax) & (ydata>=ymin) & (ydata<=ymax)]
                    col.set_offsets(xy[vis])
           
        
            return 
        
        # if ax is None:
        #     ax=plt.gca()
        # remove_nonvisible_on_screen()
        # fig.savefig('figs/eigenvals/{:s}/{:s}.png'.format('Eig', title))
        # fig.savefig('figs/eigenvals/{:s}/{:s}.pdf'.format('Eig', fig.get_axes()[0].title.get_text()), format="pdf")
        fig.savefig('figs/eigenvals/{:s}/{:s}.pdf'.format('Eig', title), format="pdf")
        # tikzplotlib.clean_figure(fig)
        # tikzplotlib.save("figs/eigenvals/{:s}/{:s}.tex".format('Eig', fig.get_axes()[0].title.get_text()),extra_tikzpicture_parameters=['scale=0.6'],
        #                  extra_axis_parameters=['yticklabel style={/pgf/number format/.cd,fixed,fixed zerofill,precision=3}'])
    plt.show() 

    return fig


        
def plot_eigenvalues2(eig_vals, atr='', color='#3a32a8', xlims=(-60,10), ylims=(-100,100), l0=None, lw=10, fig=None, label=None, number=False, SAVE=False):
    if fig is None:
        fig, ax = plt.subplots(figsize=(W, H))
    else:
        plt.figure(fig, figsize=(W, H))

    if eig_vals.ndim == 1:
        eig_vals = np.expand_dims(eig_vals, 1)

    norm = mcolors.Normalize(vmin=0, vmax=eig_vals.shape[1] - 1)
    cmap = cm.viridis

    if l0 is not None:
        vals = l0[np.flatnonzero(abs(l0) > TOL)]
        # plt.scatter(vals.real, vals.imag, color=color, linewidth=lw, label=label)
        if number:
            for i, val in enumerate(l0):
                if abs(val) > TOL:
                    plt.annotate(i, (val.real, val.imag), fontsize=20)
    else:
        vals = eig_vals[:, 0][np.flatnonzero(abs(eig_vals[:, 0]) > TOL)]
        if number:
            for i, val in enumerate(eig_vals[:, 0]):
                if abs(val) > TOL:
                    plt.annotate(i, (val.real, val.imag), fontsize=20)
        # else:
        #     plt.scatter(vals.real, vals.imag, color=color, linewidth=lw, label=label)

    if eig_vals.shape[1] > 1:
        for i in range(eig_vals.shape[1]):
            e_vals = eig_vals[:, i]
            color = cmap(norm(i))
            plt.scatter(e_vals.real, e_vals.imag, color=color, linewidth=lw/10)


        norm = mcolors.Normalize(vmin=atr[1], vmax=atr[2])
        cmap = cm.viridis        
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm)
        cbar.set_label(atr[0])
    
    plt.vlines(0, -np.max(np.imag(eig_vals)), np.max(np.imag(eig_vals)), 'k')
    # plt.xlim(xlims)
    # plt.ylim(ylims)
    plt.grid()
    plt.ylabel('imag', fontsize=FS)
    plt.xlabel('real', fontsize=FS)
    plt.tick_params(labelsize=LS)

    if label is not None:
        plt.legend(fontsize=FS)

    plt.tight_layout()

    if SAVE:
        fig.savefig('figs/eigenvals/{:s}/{:s}.pdf'.format('Eig', atr[0]), format="pdf")

    return fig