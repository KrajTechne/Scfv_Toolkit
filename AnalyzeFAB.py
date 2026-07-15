import sys
import numpy as np
from StrucTools import *
import biotite.sequence as seq
import biotite.structure as struc
from Scfv import Scfv

class AnalyzeFAB():
    def __init__(self, scheme: str = "martin", verbose = False):
        self.scfv_obj = Scfv(scheme = scheme)
        self.verbose = verbose
    
    def extract_fab_seq(self, atom_array_fab):
        """ Extract full sequence of antibody Fab structure"""
        seq_protein_obj = seq.ProteinSequence()
        res_ids, fab_3aas = struc.get_residues(atom_array_fab)
        fab_1aas_list = [seq_protein_obj.convert_letter_3to1(fab_3aa) for fab_3aa in fab_3aas]
        fab_1aa_str = ''.join(fab_1aas_list)
        return fab_1aa_str
    
    def annotate_fab_seq(self, fab_seq: str, fab_id: str = "fab"):
        """ Annotate Fab seq using the Scfv class functions"""
        # Create a fab dictionary using the fab_seq and fab_id
        self.scfv_obj.update_seqs(seq_id = fab_id, seq = fab_seq)
        # Annotate seq using the Scfv class
        annotated_fab = self.scfv_obj.annotate_seqs()
        return annotated_fab[fab_id]
    
    def extract_fab_information(self, struc_fab_path: str, fab_id: str = "fab"):
        """ Extract core information from the FAB structure for use in subsequent functions"""

        atom_array_fab = extract_atom_array(struc_file_path = struc_fab_path, ca_only = False)
        fab_1aa_str = self.extract_fab_seq(atom_array_fab = atom_array_fab)
        annotated_fab = self.annotate_fab_seq(fab_seq = fab_1aa_str, fab_id = fab_id)
        fr_mask, cdr_mask, _ = self.scfv_obj.generate_scfv_regions_mask(scfv_id = fab_id, linker_length = 0)
        
        num_fab_residues = struc.get_residue_count(atom_array_fab)
        print("Number of Residues in Fab: ", num_fab_residues)
        print("Size of fr_mask: ", len(fr_mask))
        print("Size of CDR Mask: ", len(cdr_mask))

        self.fab_dict = {"name" : fab_id,
                         "atom_array" : atom_array_fab,
                         "seq" : fab_1aa_str,
                         "seq_heavy" : annotated_fab['heavy']['seq'],
                         "seq_light" : annotated_fab['light']['seq'],
                         "annotated_fab" : annotated_fab,
                         "num_residues" : num_fab_residues,
                         "annotated_fab" : annotated_fab,
                         "fr_mask" : fr_mask,
                         "cdr_mask" : cdr_mask}
    
    def compute_sasa_sidechain(self, atom_array):
        """ Compute SASA of sidechain atoms and aggregate into per-residue SASA """
        # 1. Extract side chain atoms and in case of Glycine (CA atom is used as a proxy)
        atom_array_sidechain = extract_sidechain_atom_array(atom_array)
        # 2. Compute SASA for each residue (sum of per-atom SASA)
        sasa_sidechain = compute_sasa(atom_array_sidechain)
        return sasa_sidechain
    
    def compute_sasa_reduction_due_to_target(self, struc_fab_path: str,  struc_fab_target_path: str):
        """ Compute SASA reduction due to target binding to Fab. Use the SASA reduction to identify residue positions involved for binding to target. """

        # 1. Extract Fab information (atom_array_fab and number of residues in fab)
        self.extract_fab_information(struc_fab_path= struc_fab_path)

        # 2. Extract atom array of Fab-target complex
        atom_array_fab_target = extract_atom_array(struc_file_path = struc_fab_target_path, ca_only = False)

        # 2.5: Identify location of Fab residues in the fab-target complex based on intersection of atoms in the structures: Fab and Fab-target complex
        atom_mask_fab = struc.filter_intersection(atom_array_fab_target, self.fab_dict['atom_array'])
        residue_mask_fab = struc.apply_residue_wise(atom_array_fab_target, atom_mask_fab, np.all)

        # 3. Compute SASA of sidechain atoms for Fab and Fab-target complex
        sasa_sidechain_fab = self.compute_sasa_sidechain(self.fab_dict['atom_array'])
        sasa_sidechain_fab_target = self.compute_sasa_sidechain(atom_array_fab_target)

        # 4. Extract SASA of residues corresponding to Fab from the sasa calculation of fab-target complex. Identified from step 2.5
        sasa_fab_in_presence_target = sasa_sidechain_fab_target[residue_mask_fab]

        # 5. Compute reduction of FAB per-residue SASA in presence of target
        sasa_reduction_in_presence_target = 100 * ((sasa_sidechain_fab - sasa_fab_in_presence_target) / sasa_sidechain_fab)
        self.fab_dict['sasa_reduction_in_presence_target'] = sasa_reduction_in_presence_target

        # 6. Identify paratope residues based on SASA reduction due to target
        paratope_indices_dict = self.identify_paratope_residues(sasa_reduction_in_presence_target)

        return sasa_reduction_in_presence_target, paratope_indices_dict
    
    def identify_paratope_residues(self, sasa_reduction_in_presence_target):
        """ Identify paratope residues based on SASA reduction due to target binding
            Paratope (Residues involved in binding to target) determined based on SASA reduction >= 25%
        """
        paratope_indices = np.where(sasa_reduction_in_presence_target >= 25)[0]
        paratope_fr_indices = []
        paratope_cdr_indices = []
        for index in paratope_indices:
            if self.fab_dict['fr_mask'][index]:
                paratope_fr_indices.append(index)
            else:
                paratope_cdr_indices.append(index)
        if self.verbose:
            print("Paratope FR Residue (0-indexed) Indices: ", paratope_fr_indices)
            print("Paratope CDR Residue (0-indexed) Indices: ", paratope_cdr_indices)
        paratope_indices_dict = {'fr' : paratope_fr_indices, 'cdr' : paratope_cdr_indices}
        self.fab_dict['paratope_indices'] = paratope_indices_dict
        return paratope_indices_dict
    
    def identify_vernier_zone_residues(self, paratope_indices_dict, threshold: float = 4.0):
        """ Identify Vernier Zone Residues (Residues involved in supporting and defining both orientation and position of paratope residues) 
            Vernier Zone Residues are defined by residues within 4 Angstroms of the paratope FR residue positions and the CDR residue positions
        """
        atom_array_fab = self.fab_dict['atom_array']
        paratope_fr_indices = paratope_indices_dict['fr']
        # 1. Create residue masks of the fab length indicating where paratope fr residues are located and CDR residues are located respectively
        residue_mask_paratope_fr = np.zeros(self.fab_dict['num_residues'], dtype=bool)
        residue_mask_paratope_fr[paratope_fr_indices] = True
        residue_mask_cdr = self.fab_dict['cdr_mask']
        print("Length of residue_maks_paratope_fr: ", len(residue_mask_paratope_fr))
        print("Length of residue_mask_cdr: ", len(residue_mask_cdr))
        
        # 2. Spread residue-wide masks to create atom-wise masks
        atom_mask_paratope_fr  = struc.spread_residue_wise(atom_array_fab, residue_mask_paratope_fr)
        atom_mask_cdr = struc.spread_residue_wise(atom_array_fab, residue_mask_cdr)
        
        # 3. Apply masks to fab atom array to create atom array subsets corresponding to paratope fr residues and cdr residues
        atom_array_paratope_fr = atom_array_fab[atom_mask_paratope_fr]
        atom_array_cdr = atom_array_fab[atom_mask_cdr]
        
        # 4. Use CellList to determine residues within 4 Angstroms of paratope fr residues and cdr residues
        # Save residues as masks where residues within 4 Angstroms of paratope fr residues and cdr residues respectively are True
        cell_list_fab = struc.CellList(atom_array_fab, threshold)
        self.fab_dict['cell_list'] = cell_list_fab
        
        adjacency_matrix_cdr_contact = cell_list_fab.get_atoms(atom_array_cdr.coord, radius= threshold, as_mask= True)
        atom_mask_cdr_proximity = np.any(adjacency_matrix_cdr_contact, axis=0)
        adjacency_matrix_fr_contact = cell_list_fab.get_atoms(atom_array_paratope_fr.coord, radius= threshold, as_mask= True)
        atom_mask_paratope_fr_proximity = np.any(adjacency_matrix_fr_contact, axis=0)
        
        # 5. Define atom-wise mask for the vernier_zone residues & identify residue-wise 0-indices of the vernier_zone residues
        atom_mask_vernier_zone = atom_mask_cdr_proximity & atom_mask_paratope_fr_proximity
        residue_mask_vernier_zone = struc.apply_residue_wise(atom_array_fab, atom_mask_vernier_zone, np.any)
        residue_vernier_zone = np.where(residue_mask_vernier_zone)[0]
        if self.verbose:
            print("Vernier Zone (0-indexed) Residues: ", residue_vernier_zone)
        self.fab_dict['vernier_zone_indices'] = residue_vernier_zone

        # 6. Save all atom-wise & residue masks as a dictionary
        atom_masks_dict = {'paratope_fr' : atom_mask_paratope_fr, 'cdr' : atom_mask_cdr, 'vernier_zone' : atom_mask_vernier_zone}
        residue_masks_dict = {'paratope_fr' : residue_mask_paratope_fr, 'cdr' : residue_mask_cdr, 'vernier' : residue_mask_vernier_zone}
        self.fab_dict['residue_masks'] = residue_masks_dict
        self.fab_dict['atom_masks'] = atom_masks_dict
        
        return residue_vernier_zone, atom_masks_dict
    
    def identify_upper_core_residues(self, atom_masks_dict, threshold: float = 4.0):
        """ Identify the upper core residues 
                - Defined as residues within the core of the Fab responsible for maintaining overall shape and position of the Fab target-binding residues and its vernier zone residues
            Identified by residues within 3 Angstroms of the Fab target-binding residues and its vernier zone residues and within the core of the Fab
            Fab core residues defined by Relative Surface Area (RSA) <= 0.25 or 25%
        """
        # 1. Create atom-wise mask to slice the fab atom array
        mask_binding_fr_cdr = atom_masks_dict['paratope_fr'] | atom_masks_dict['cdr'] | atom_masks_dict['vernier_zone']
        atom_array_fab = self.fab_dict['atom_array']
        atom_array_fab_binding = atom_array_fab[mask_binding_fr_cdr]
        
        # 1.5 Extract residue indices of Fab-target binding residues and its vernier zone residues
        residue_mask_indices_binding_fr_cdr = struc.apply_residue_wise(atom_array_fab, mask_binding_fr_cdr, np.any)
        self.fab_dict['residue_masks']['paratope_fr_cdr_vernier'] = residue_mask_indices_binding_fr_cdr
        residue_indices_binding_fr_cdr = np.where(residue_mask_indices_binding_fr_cdr)[0] 


        # 2. Use CellList to determine residues within 4 Angstroms of Fab target-binding residues and its vernier zone residues
        # Save residues as masks where residues within 4 Angstroms of Fab target-binding residues and its vernier zone residues are True
        cell_list_fab = self.fab_dict['cell_list']
        adjacency_matrix_fab_binding = cell_list_fab.get_atoms(atom_array_fab_binding.coord, radius= threshold, as_mask= True)
        atom_mask_potential_upper_core = np.any(adjacency_matrix_fab_binding, axis=0)
        
        # 3. Extract indices of potential upper core residues
        residue_mask_potential_upper_core = struc.apply_residue_wise(atom_array_fab, atom_mask_potential_upper_core, np.any)
        residue_indices_potential_upper_core = np.where(residue_mask_potential_upper_core == True)[0]
        if self.verbose:
            print("Potential Upper Core Residue (0-indexed) Indices: ", residue_indices_potential_upper_core)

        # 4. Identify Surface and Core Residues within the Fab Structure
        residue_mask_surface_core, residue_indices_surface_core = identify_surface_core_residues(atom_array_fab)

        # 5. Identify common residue indices within the core residue indices and potential upper core residue indices
        residue_mask_upper_core = residue_mask_potential_upper_core & residue_mask_surface_core['core']
        residue_indices_upper_core = np.where(residue_mask_upper_core)[0]
        if self.verbose:
            print("Upper Core Residue (0-indexed) Indices: ", residue_indices_upper_core)
        self.fab_dict['upper_core_indices'] = residue_indices_upper_core
        self.fab_dict['residue_masks']['upper_core'] = residue_mask_upper_core
        self.fab_dict['residue_masks']['surface'] = residue_mask_surface_core['surface']
        self.fab_dict['residue_masks']['core'] = residue_mask_surface_core['core']
        
        return residue_indices_upper_core
    
    def fill_gaps_and_remove_isolated_residues(self, residues):
        """
        Smooths a list of residue indices by filling small gaps and removing isolated residues.
        Used because MPNN is an autoregressive message passing network and works best with sets of continuous fixed residues
        Adapted from https://github.com/jbderoo/scFv_Pmpnn_AF2
        """
        if len(residues) == 0:
            return np.array([], dtype=int)
        
        # Ensure inputs are sorted unique integers
        filled_residues = sorted(list(set(residues)))
        intermediate_residues = []

        # 1. Fill Gaps
        i = 0
        while i < len(filled_residues) - 1:
            current_res = filled_residues[i]
            next_res = filled_residues[i+1]
            intermediate_residues.append(current_res)

            gap = next_res - current_res
            # If gap is <= 3 (e.g., residues 10 and 13), fill range (11, 12)
            if gap <= 3:
                intermediate_residues.extend(range(current_res + 1, next_res))
        
            i += 1
    
        # Append the final residue
        intermediate_residues.append(filled_residues[-1])

        # 2. Remove Isolated Residues
        final_residues = []
        # Convert to set for O(1) lookups during check, though list is small enough it matters little
        check_set = set(intermediate_residues) 
    
        for res in intermediate_residues:
            # specific check: does this residue have a neighbor within distance 3?
            # We check -3 to +3, excluding 0.
            has_neighbors = False
            for offset in range(1, 4):
                if (res + offset) in check_set or (res - offset) in check_set:
                    has_neighbors = True
                    break
        
            if has_neighbors:
                final_residues.append(res)

        return np.array(sorted(list(set(final_residues))))
    
    def analyze_fab(self, struc_fab_path: str, struc_fab_target_path: str, threshold: float = 4.0):
        """ Analyze Fab structure to identify:
                1. SASA reduction due to target binding to Fab
                2. Paratope residues (Residues involved in binding to target as determined by step 1's SASA Reduction >= 25%)
                3. Vernier Zone Residues (Residues supporting Fab-target binding FR residues and CDR residues)
                    Defined by being within 4 Angstroms of both the Fab-target binding FR residues and the CDR residues
                4. Upper Core Residues (Residues supporting Fab-target binding FR residues & CDR residues, but present within core of Fab structure)
                    Defined by being within 4 Angstroms of Fab-target binding FR residue and CDR residues while being in the core of the Fab structure
                5. Fixed Residues (Residues in the upper core, vernier zone, or binding to the target (specific FR and all CDR residues))
        """
        # Steps 1 & 2: Compute SASA reduction due to target binding to Fab & Identity paratope residues
        sasa_reduction_in_presence_target, paratope_indices_dict = self.compute_sasa_reduction_due_to_target(struc_fab_path = struc_fab_path, struc_fab_target_path = struc_fab_target_path)
        
        # Step 3: Identify Fab residues supporting Fab-target binding (Vernier Zone)
        residue_indices_vernier_zone, atom_wise_masks = self.identify_vernier_zone_residues(paratope_indices_dict, threshold = threshold) 

        # Step 4: Identify Upper Core Residues
        residue_indices_upper_core = self.identify_upper_core_residues(atom_masks_dict = atom_wise_masks, threshold = threshold)

        # Step 5: Identify fixed residues for design as concatenation between upper core residues and fab-target binding residues
        # Possible for the fab-target binding residues to not be a core residue, but must be kept since they are responsible for binding to the target
        #residue_indices_combined = np.concatenate((residue_indices_binding_fr_cdr, residue_indices_upper_core))
        #residue_indices_fixed = np.unique(residue_indices_combined)
        residue_mask_fixed = self.fab_dict['residue_masks']['upper_core'] | self.fab_dict['residue_masks']['paratope_fr_cdr_vernier']
        residue_indices_fixed_raw = np.where(residue_mask_fixed)[0] # Raw because it is all the residues with gaps so no smoothing in between

        # Step 6: Apply the smoothing function to the fixed residues
        residue_indices_fixed = self.fill_gaps_and_remove_isolated_residues(residue_indices_fixed_raw)
        
        # Re-generate the boolean mask based on the new smoothed indices
        # This ensures the mask matches the indices for consistency
        residue_mask_fixed = np.zeros(self.fab_dict['num_residues'], dtype=bool)
        residue_mask_fixed[residue_indices_fixed] = True
        
        if self.verbose:
            print("Fixed Residue (0-indexed) Indices: ", residue_indices_fixed)
        
        # Step 6: Save Fab fixed residue indices and associated mask to Fab dictionary
        self.fab_dict['residue_masks']['fixed'] = residue_mask_fixed
        self.fab_dict['fixed_indices'] = residue_indices_fixed

        return residue_indices_fixed





    
        

