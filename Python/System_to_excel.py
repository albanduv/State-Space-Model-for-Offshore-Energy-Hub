# -*- coding: utf-8 -*-
"""
Created on Tue Sep 10 11:34:18 2024

@author: ajdu
"""

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import PatternFill
import colorsys
from numpy import linalg as LA
import sympy as sp
import pandas as pd



def lighten_color(color, lighten_percent):
    """Returns a lightened version of the hex color based on the lighten_percent."""
    # Convert hex color to RGB
    color = color.lstrip('#')
    r = int(color[0:2], 16)
    g = int(color[2:4], 16)
    b = int(color[4:6], 16)
    
    # Lighten color by percentage
    r = int(r + (255 - r) * lighten_percent)
    g = int(g + (255 - g) * lighten_percent)
    b = int(b + (255 - b) * lighten_percent)
    
    # Convert back to hex
    return f"{r:02X}{g:02X}{b:02X}"
    
def generate_colors(num_colors):
    colors = []
    for i in range(num_colors):
        # Generate a unique hue for each color (varying the hue over the whole spectrum)
        hue = i / num_colors
        r, g, b = colorsys.hsv_to_rgb(hue, 0.7, 1.0)  # Fixed saturation (0.7) and value (1.0)
        # Convert RGB values (0-1 range) to Hex
        rgb = (int(r * 255), int(g * 255), int(b * 255))
        hex_color = '{:02X}{:02X}{:02X}'.format(*rgb)
        colors.append(hex_color)
    return colors




def write_L_map(SS_list, sheet, wb, input_System, output_System, bus, branch, Print=True):
    # Write the headers in the first row, including the latex_name column
    headers = ["group", "comp", "idx", "vector", "name", "latex_name"]
    if Print:
        print(headers)
    for col, header in enumerate(headers, start=1):
        sheet.cell(row=1, column=col).value = header
    
    base_colors = generate_colors(len(SS_list)+2)
    
    # Start writing data from row 2
    row = 2
    
    for group_index, SS in enumerate(SS_list, start=1):
        row_init = row
        # Get names for the states from SS.get_name()
        state_names = SS.get_state_names()  # This should return a list of state names
        input_names = SS.get_input_names()
        output_names = SS.get_output_names()
        
        # Fetch xo, uo, and ABCD matrices using the defined methods of SS
        xo_SS = len(state_names)
        uo_SS = len(input_names)
        # ASS, BSS, CSS, DSS = SS.abcd_linear(xo_SS, uo_SS)  # Assumed method to get A, B, C, D matrices

        # Write the states (corresponding to xo_SS)
        for idx, name in enumerate(state_names[:xo_SS], start=1):
            sheet.cell(row=row, column=1).value = "comp"  # group
            sheet.cell(row=row, column=2).value = group_index  # comp
            sheet.cell(row=row, column=3).value = idx  # idx (1 to len(xo_SS))
            sheet.cell(row=row, column=4).value = "state"  # vector type
            sheet.cell(row=row, column=5).value = name  # name (from SS.get_name())
            sheet.cell(row=row, column=6).value = name  # latex_name mirrors name
            row += 1
            if Print:
                print(SS.get_label(), "     ", group_index, "     ", idx, "     ", "state     ", name)

        # Write the inputs (fixed names Vx, Vy)
        for idx, name in enumerate(input_names, start=1):
            sheet.cell(row=row, column=1).value = "comp"  # group
            sheet.cell(row=row, column=2).value = group_index  # comp
            sheet.cell(row=row, column=3).value = idx  # idx (1 to len(uo_SS))
            sheet.cell(row=row, column=4).value = "input"  # vector type
            sheet.cell(row=row, column=5).value = name  # fixed input name (Vx, Vy)
            sheet.cell(row=row, column=6).value = name  # latex_name mirrors name
            row += 1
            if Print:
                print(SS.get_label(), "     ", group_index, "     ", idx, "     ", "input     ", name)

        # Write the outputs (fixed names Ix, Iy)
        for idx, name in enumerate(output_names, start=1):
            sheet.cell(row=row, column=1).value = "comp"  # group
            sheet.cell(row=row, column=2).value = group_index  # comp
            sheet.cell(row=row, column=3).value = idx  # idx (1 to Y, the number of outputs)
            sheet.cell(row=row, column=4).value = "output"  # vector type
            sheet.cell(row=row, column=5).value = name  # fixed output name (Ix, Iy)
            sheet.cell(row=row, column=6).value = name  # latex_name mirrors name
            row += 1
            if Print:
                print(SS.get_label(), "     ", group_index, "     ", idx, "     ", "output     ", name)
        
        base_color = base_colors[group_index-1]
        light_color = lighten_color(base_color, 0.6) 
        fill = PatternFill(start_color=light_color, end_color=light_color, fill_type="solid")
        cells_to_fill = [f"{col}{r}" for col in ['A', 'B', 'C', 'D', 'E', 'F'] for r in range(row_init, row)]
        
        for cell in cells_to_fill:
            sheet[cell].fill = fill
            

    row_init = row        
    for idx_sys, input_sys in enumerate(input_System):
        sheet.cell(row=row, column=1).value = "sys"  # group
        sheet.cell(row=row, column=2).value = 0  # comp
        sheet.cell(row=row, column=3).value = idx_sys+1
        sheet.cell(row=row, column=4).value = "input"  # vector type
        sheet.cell(row=row, column=5).value = input_sys  # fixed output name (Ix, Iy)
        sheet.cell(row=row, column=6).value = input_sys  # latex_name mirrors name 
        row += 1
        if Print:
            print("sys      ", 0, "     ", idx_sys+1, "     ", "input     ", input_sys)

              
    for idx_sys, output_sys in enumerate(output_System):
        sheet.cell(row=row, column=1).value = "sys"  # group
        sheet.cell(row=row, column=2).value = 0  # comp
        sheet.cell(row=row, column=3).value = idx_sys+1
        sheet.cell(row=row, column=4).value = "output"  # vector type
        sheet.cell(row=row, column=5).value = output_sys  # fixed output name (Ix, Iy)
        sheet.cell(row=row, column=6).value = output_sys  # latex_name mirrors name 
        row += 1
        if Print:
            print("sys      ", 0, "     ", idx_sys+1, "     ", "output     ", output_sys)

        
    base_color = base_colors[-1]
    light_color = lighten_color(base_color, 0.6) 
    fill = PatternFill(start_color=light_color, end_color=light_color, fill_type="solid")
    cells_to_fill = [f"{col}{r}" for col in ['A', 'B', 'C', 'D', 'E', 'F'] for r in range(row_init, row)]
    
    for cell in cells_to_fill:
        sheet[cell].fill = fill   
        
        
        

def print_matrix_formatted(xo_SS, uo_SS, ASS, BSS, CSS, DSS, sheet_name, SS):
    X = len(xo_SS)  # Length of xo_SS
    Y = np.shape(DSS)[0]  # Length of outputs
    U = np.shape(DSS)[1]  # Length of inputs
    
    # Print the sheet name
    print(f"\n{sheet_name} ", SS.get_label())
    
    # Print the header row
    header_row = [" "] + [f"x{i+1}" for i in range(X)] + [f"u{i+1}" for i in range(U)]
    print("    ".join(header_row))
    
    # Print the matrix ASS and BSS with dx labels
    for row in range(X):
        row_data = [f"dx{row+1}"] + [f"{ASS[row][col]:.2f}" for col in range(X)] + [f"{BSS[row][col]:.2f}" for col in range(U)]
        print("    ".join(row_data))
        
    # Print the matrix CSS and DSS with y labels
    for row in range(Y):
        row_data = [f"y{row+1}"] + [f"{CSS[row][col]:.2f}" for col in range(X)] + [f"{DSS[row][col]:.2f}" for col in range(U)]
        print("    ".join(row_data))



def write_to_excel_and_print(SS_list, filename, input_System, output_System, bus, branch, n_off, n_wf, lnd, Print=True):
    #TODO split the function in two, and remove the printing part in excel
    """
    Creates the ABCD matrix and write them in excel.
    This step should be improved and splitted. 
    A separated function should compute the ABCD matrix, whereas this one should only print them.

    Args:
        SS_list (list): list of dynamic_model 
        filename (string): Name of the excel file
        input_System (list): list of strings
        bus (dataframe): output of the power flow
        branch (dataframe): output of the power flow
        n_off (int): number of offshore converters
        n_wf (int): number of wind farms
        
    Returns:
        none
    """
    
    wb = Workbook()
    
    # Create "L_map" sheet as the first sheet
    l_map_sheet = wb.active
    l_map_sheet.title = "L_map"
    write_L_map(SS_list, l_map_sheet, wb, input_System, output_System, bus, branch, Print)
    
    # Write the L_map data
    sheet = wb.create_sheet(title="var")
    headers = ["variable", "value", "unit", "name"]

    for col, header in enumerate(headers, start=1):
        sheet.cell(row=1, column=col).value = header

    for i, SS in enumerate(SS_list):
        # Sheet name based on SS index (SS0, SS1, SS2, etc.)
        sheet_name = f"SS{i}"
        sheet = wb.create_sheet(title=sheet_name)
                
        # Fetch xo, uo, and ABCD matrices using the defined methods of SS
        xo_SS = SS.init_state()  
        uo_SS = SS.get_initial_input()  
        ASS, BSS, CSS, DSS = SS.abcd_linear(xo_SS, uo_SS)


        # Print the formatted matrix for this SS
        # print_matrix_formatted(xo_SS, uo_SS, ASS, BSS, CSS, DSS, sheet_name, SS)
        

        # Get the dimensions
        X = len(xo_SS)  # Length of xo_SS
        Y = np.shape(DSS)[0]  # Length of outputs
        U = np.shape(DSS)[1]  # Length of inputs

        # Write "x1", "x2", ..., "xX" horizontally in the header row starting from B1 (row 1)
        for col in range(X):  # Start from column B (which is index 2)
            sheet.cell(row=1, column=col + 2).value = f"x{col + 1}"

        # Write "u1", "u2", ..., "uY" horizontally in the second row starting from B2
        for col in range(U):  # Start from column B
            sheet.cell(row=1, column=col + X + 2).value = f"u{col + 1}"

        # Write "x1", "x2", ..., "xX" vertically starting from A2 (first column)
        for row in range(X):  # Start from row 2
            sheet.cell(row=row + 2, column=1).value = f"dx{row + 1}"

        # Write "y1", "y2", ..., "yY" vertically starting from A(X+2) (first column)
        for row in range(Y):  # Starting from row X + 2
            sheet.cell(row=row + X + 2, column=1).value = f"y{row + 1}"

        # Fill in the matrix ASS (X x X) starting from B2
        for row in range(X):
            for col in range(X):
                value = ASS[row][col]
                value = float(value) if isinstance(value, sp.Basic) else value
                sheet.cell(row=row + 2, column=col + 2).value = value if value != 0 else None

        # Fill in the matrix BSS (X x U) starting from B(X+2)
        for row in range(X):
            for col in range(U):
                value = BSS[row][col]
                value = float(value) if isinstance(value, sp.Basic) else value  # Convert sympy value to float
                if value.imag != 0:
                    print("here")
                sheet.cell(row=row + 2, column=col + X + 2).value = value if value != 0 else None
        
        # Fill in the matrix CSS (Y x X) starting from (X+2, B2)
        for row in range(Y):
            for col in range(X):
                value = CSS[row][col]
                value = float(value) if isinstance(value, sp.Basic) else value  # Convert sympy value to float
                sheet.cell(row=row + X + 2, column=col + 2).value = value if value != 0 else None
        
        # Fill in the matrix DSS (Y x U) starting from (X+2, B(X+2))
        for row in range(Y):
            for col in range(U):
                value = DSS[row][col]
                value = float(value) if isinstance(value, sp.Basic) else value  # Convert sympy value to float
                sheet.cell(row=row + X + 2, column=col + X + 2).value = value if value != 0 else None

    # Save the workbook
    wb.save(filename)

