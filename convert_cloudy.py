# -*- coding: utf-8 -*-
"""Short script to read cloudy table files and output numpy arrays."""

import re
import os.path as path
import glob
import numpy as np
import scipy.interpolate as intp
from scipy.ndimage import map_coordinates

#Max number of ion species to count
nions = 17
#Hydrogen mass fraction, used to convert gas density to hydrogen density. The same as in fake_spectra.
hy_mass = 0.76
cloudy_dir = path.join(path.dirname(__file__),"ion_out_photo_atten/")

def handle_single_line(splitline):
    """Short function to handle a single cloudy line, split by whitespace, and deal with lack of spaces"""
    #Sometimes Cloudy fails to put a space between output columns, giving eg, 0.000-30.000.
    #Elements are <= 0, so each new column starts with a minus sign. Only the first may be
    #without one: it is then 0.000, an ion fraction of one, and must not be dropped.
    outline = []
    for elem in splitline:
        if re.fullmatch(r"-?[0-9]+\.[0-9]*(-[0-9]+\.[0-9]*)+", elem):
            outline.extend([float(ss) for ss in re.findall(r"-?[0-9]+\.[0-9]*", elem)])
        else:
            #Either a single number or some text
            try:
                outline.append(float(elem))
            except ValueError:
                outline.append(elem)
    return outline

def convert_single_file(ion_table):
    """Convert a single file to a numpy (text) format.
    Discard all metals except the 9 we follow in Arepo, which are:
    H, He, C, N, O, Ne, Mg, Si, Fe
    Output an 8 x 22 array, the number of ions of iron cloudy gives.
    Array elements greater than the physical ionisation of the metal will be set to -30
    which is what cloudy uses for log(0).
    """
    #Species names to search the cloudy table for
    species = ("Hydrogen", "Helium", "Carbon", "Nitrogen", "Oxygen", "Neon", "Magnesium", "Silicon", "Iron")
    #Next element
    elmt = 0
    num_table = -30*np.ones((np.size(species), nions))

    f=open(ion_table)
    line = f.readline()
    while line != "" and elmt < np.size(species):
        #This line contains a species we want
        if re.search(species[elmt],line):
            #Split with whitespace
            splitline=line.split()
            #Remove name column
            if splitline[0] == species[elmt]:
                splitline = splitline[1:]
            else:
                splitline[0] = re.sub(species[elmt], "", splitline[0])
            splitline = handle_single_line(splitline)
            #Ignore H2 formation
            if species[elmt] == "Hydrogen":
                num_table[elmt,0:2] = np.array(splitline)[:2]
            #Set table
            else:
                num_table[elmt, 0:np.size(splitline)] = np.array(splitline)
            #Iron will continue onto a second line.
            #Ignore ion species > 17. This only affects iron at high densities
            #if species[elmt] == "Iron":
            #    line2 = f.readline()
            #    splitline2 = line2.split()
            #    splitline2 = handle_single_line(splitline2)
            #    start = np.size(splitline)
            #    num_table[elmt, start:(start+np.size(splitline2))] = np.array(splitline2)
            elmt+=1
        line = f.readline()
    return num_table

def grid_dir(dens, temp):
    """Get the name of the subdirectory for a (log) density and temperature: h$DENS/T$TEMP.
    Round off floating point error, as python 3 would otherwise print 3.1 as 3.0999999999999996."""
    #Adding zero turns -0.0 into 0.0
    return path.join("h"+str(round(float(dens), 4)+0.), "T"+str(round(float(temp), 4)))

def read_all_tables(dens, temp, directory):
    """
    Read a batch of tables on a grid of density (dens) and temperature (rho) from a directory.
    Subdirs are in the form: zz$red/h$DENS/T$TEMP/
    Returns a table with the indices:
    REDSHIFT, DENSITY, TEMPERATURE, SPECIES, ION
    """
    #Last two indices are num. species and n. ions
    #Deduce number of redshift bins by globbing directories.
    zdirs = glob.glob(path.join(directory, "zz*"))
    zdirs.sort()
    nred = np.size(zdirs)
    assert nred > 0
    nrho = np.size(dens)
    ntemp = np.size(temp)
    tables = np.empty([nred, nrho, ntemp,9, nions])
    for zz in range(nred):
        zdir = zdirs[zz]
        for rr in range(nrho):
            for tt in range(ntemp):
                ionfile = path.join(zdir, grid_dir(dens[rr], temp[tt]), "ionization.dat")
                tables[zz,rr,tt,:,:] = convert_single_file(ionfile)
    return tables

def read_redshifts(directory):
    """Deduce the redshift information from the directory structure."""
    zdirs = glob.glob(path.join(directory, "zz*"))
    zdirs.sort()
    if len(zdirs) == 0:
        raise IOError("No directories found")
    #Redshifts may not be integers, eg, zz2.5
    return np.array([float(path.basename(zdir)[2:]) for zdir in zdirs])

class CloudyTable(object):
    """Class to interpolate tables from cloudy for a desired redshift, density and temperature"""
    def __init__(self, redshift, directory=cloudy_dir):
        """Read a cloudy table from somewhere"""
        self.savefile = path.join(directory,"cloudy_table.npz")
        self.dens = np.arange(-7,4,0.2)
        self.temp = np.arange(3,8.6, 0.05)
        self.species = ("H", "He", "C", "N", "O", "Ne", "Mg", "Si", "Fe")
        #Solar abundances from Asplund 2009 / Grevasse 2010 (which is used in Cloudy 13, Hazy Table 7.3).
        self.solar = {"H":1, "He":0.1, "C":3.55e-4,"N":9.33e-5,"O":7.41e-4,"Ne":1.17e-4,"Mg":3.8e-5,"Si":3.55e-5,"Fe":3.24e-5}
        try:
            datafile = np.load(self.savefile)
            self.table = datafile["table"]
            nredshift = np.shape(self.table)[0]
            if "reds" in datafile:
                self.reds = datafile["reds"]
            else:
                #Older files do not contain the redshifts: deduce them from the
                #directories, or if those are not present assume integers from zero.
                try:
                    self.reds = read_redshifts(directory)[:nredshift]
                except IOError:
                    self.reds = np.arange(0,nredshift)
        except (IOError, KeyError):
            self.table = read_all_tables(self.dens, self.temp, directory)
            self.reds = read_redshifts(directory)
            self.save_file()
        assert np.size(self.reds) == np.shape(self.table)[0]
        self.directory = directory
        #Set up interpolation objects
        #Redshift is first axis.
        #Snapshot redshifts are not exact, so may be very slightly outside the table.
        (zmin, zmax) = self.get_red_bounds()
        if zmin - 0.01 < redshift < zmax + 0.01:
            redshift = np.clip(redshift, zmin, zmax)
        red_ints = intp.interp1d(self.reds, self.table,axis = 0)
        self.red_table = red_ints(redshift)

    def get_temp_bounds(self):
        """Get the range of temperatures over which the interpolation is valid"""
        return (10**np.min(self.temp), 10**np.max(self.temp))

    def get_dens_bounds(self):
        """Get the range of densities over which the interpolation is valid"""
        return (10**np.min(self.dens), 10**np.max(self.dens))

    def get_red_bounds(self):
        """Get the range of redshifts over which the interpolation is valid"""
        return (np.min(self.reds), np.max(self.reds))

    def ion(self,species, ion, rho, temp):
        """Interpolate a table onto given redshift, density and temperature for species
        Returns the ionisation fraction (not the log).
        rho is the total gas density (including helium and metals) in protons / cm^3, ie, rho / m_p.
        If you have the hydrogen number density, divide it by hy_mass first. Internally the log is taken
        temp is the temperature in K
        species is the element name of the metal species we want
        ion is the ionisation number, starting from 1, so CIV is ('C', 4).
        Returns the fraction of this ion in the species
        """
        #Cloudy takes hden, the hydrogen number density, so convert from the gas density.
        #Use the hydrogen fraction of the simulated gas, not of the gas in the cloudy run.
        #Make a new array, so that we do not change the one belonging to the caller.
        nH = hy_mass * np.asarray(rho)
        cspe = self.species.index(species)
        #raise exception if too far outside grid
        if np.log10(np.max(nH)) > np.max(self.dens)+0.2:
            raise ValueError("Hydrogen density "+str(np.max(nH))+" larger than allowed")
        if np.log10(np.min(nH)) < np.min(self.dens)-0.2:
            raise ValueError("Hydrogen density "+str(np.min(nH))+" smaller than allowed")
        if np.log10(np.max(temp)) > np.max(self.temp)+0.2:
            raise ValueError("Temperature "+str(np.max(temp))+" larger than allowed")
        if np.log10(np.min(temp)) < np.min(self.temp)-0.2:
            raise ValueError("Temperature "+str(np.min(temp))+" smaller than allowed")
        #Grid coords.
        crho = (np.log10(nH)-self.dens[0])*(np.size(self.dens)-1)/(self.dens[-1]-self.dens[0])
        ctemp = (np.log10(temp)-self.temp[0])*(np.size(self.temp)-1)/(self.temp[-1]-self.temp[0])
        coords = np.vstack((crho, ctemp))
        #mode = nearest handles points outside the grid - they get put onto the nearest grid point
        #Use linear interpolation (order = 1) of the log. The default cubic spline overshoots where the table
        #is steep, especially next to the -30 which means zero, and gives ion fractions much larger than one.
        ions = map_coordinates(self.red_table[:,:,cspe,ion-1],coords, order=1, mode='nearest')
        return 10**ions

    def get_solar(self,species):
        """Get the solar metallicity for a species"""
        cspe = self.species.index(species)
        return self.solar[cspe]

    def save_file(self):
        """
        Saves tables to a file, because they are slow to generate.
        File is hard-coded to be directory/cloudy_table.npz.
        """
        np.savez(self.savefile,table=self.table,reds=self.reds)



