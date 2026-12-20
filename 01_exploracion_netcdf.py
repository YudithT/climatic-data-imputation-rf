import os
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

# Ruta relativa genérica al archivo NetCDF
ruta = "data/datos_estaciones_ejemplo.nc"

# Verificar si el archivo existe y abrir el dataset
if os.path.exists(ruta):
    print("Archivo encontrado")
    ds = xr.open_dataset(ruta)
else:
    raise FileNotFoundError(f"Archivo no encontrado en: {ruta}")

# Mostrar contenido general del dataset
print(ds)

# Obtener lista de estaciones disponibles
estaciones = list(ds["estacion"].values)

# Mostrar coordenadas de las estaciones
print("\nCoordenadas de las estaciones:")
for i, nombre in enumerate(estaciones):
    lat = ds["latitud"].values[i]
    lon = ds["longitud"].values[i]
    print(f"{i + 1}. {nombre}: lat = {lat:.4f}, lon = {lon:.4f}")

variables = list(ds.data_vars)


def mostrar_variables_en_columnas(variables, columnas=3):
    print("\nVariables meteorológicas disponibles:")
    for i in range(0, len(variables), columnas):
        fila = ""
        for j in range(columnas):
            if i + j < len(variables):
                num = i + j + 1
                var = variables[i + j]
                fila += f"{num}. {var:<15}"
        print(fila)


def elegir_estacion():
    while True:
        try:
            opcion = int(input("\nSeleccione una estación (número): "))
            if 1 <= opcion <= len(estaciones):
                return estaciones[opcion - 1]
            print("Número fuera de rango.")
        except ValueError:
            print("Ingrese un número válido.")


def elegir_variable():
    while True:
        try:
            opcion = int(input("\nSeleccione una variable (número): "))
            if 1 <= opcion <= len(variables):
                return variables[opcion - 1]
            print("Número fuera de rango.")
        except ValueError:
            print("Ingrese un número válido.")


def elegir_rango_fechas_por_ano_mes(ds):
    fechas = pd.to_datetime(ds["Tiempo"].values)
    anio_min = fechas.min().year
    anio_max = fechas.max().year

    print(f"\nRango disponible: {anio_min} - {anio_max}")
    while True:
        try:
            anio_i = int(input("Año de inicio: "))
            mes_i = int(input("Mes de inicio (1-12): "))
            anio_f = int(input("Año de fin: "))
            mes_f = int(input("Mes de fin (1-12): "))

            fecha_inicio = f"{anio_i}-{mes_i:02d}-01"
            fecha_fin = f"{anio_f}-{mes_f:02d}-28"
            return fecha_inicio, fecha_fin
        except ValueError:
            print("Error: valores inválidos. Intente de nuevo.")


def elegir_rango_fechas(ds):
    print("\n¿Cómo desea seleccionar el rango de fechas?")
    print("1. Todo el rango disponible")
    print("2. Elegir por año y mes")

    while True:
        opcion = input("\nOpción (1/2): ")
        if opcion == "1":
            fecha_inicio = str(pd.to_datetime(ds["Tiempo"].values[0]).date())
            fecha_fin = str(pd.to_datetime(ds["Tiempo"].values[-1]).date())
            return fecha_inicio, fecha_fin
        elif opcion == "2":
            return elegir_rango_fechas_por_ano_mes(ds)
        print("Opción inválida. Intente de nuevo.")


def mostrar_datos(ds, estacion, variable, fecha_inicio, fecha_fin):
    try:
        datos_filtrados = ds[variable].sel(
            estacion=estacion, Tiempo=slice(fecha_inicio, fecha_fin)
        )
        print(
            f"\nDatos para '{estacion}', variable '{variable}', entre {fecha_inicio} y {fecha_fin}:"
        )
        print(datos_filtrados)

        # Visualización de serie temporal
        datos_filtrados.plot()
        plt.title(f"{variable} en {estacion}")
        plt.xlabel("Tiempo")
        plt.ylabel(variable)
        plt.grid(True)
        plt.show()

        # Exportación opcional a NetCDF
        opcion = input("\n¿Desea exportar los datos filtrados a NetCDF? (s/n): ").lower()
        if opcion == "s":
            archivo = input("Ingrese nombre de archivo (ej: datos.nc): ")
            if not archivo.endswith(".nc"):
                archivo += ".nc"
            datos_filtrados.to_netcdf(archivo)
            print(f"Datos exportados a {archivo}")
            print("-----------------------------")

    except KeyError as e:
        print(f"Error al filtrar los datos: {e}")


def menu_principal():
    while True:
        estacion = elegir_estacion()
        while True:
            mostrar_variables_en_columnas(variables)
            variable = elegir_variable()
            fecha_inicio, fecha_fin = elegir_rango_fechas(ds)

            while True:
                mostrar_datos(ds, estacion, variable, fecha_inicio, fecha_fin)

                print("\n¿Desea realizar otra acción?")
                print("1. Continuar con otra variable")
                print("2. Cambiar el rango de fechas")
                print("3. Cambiar de estación")
                print("4. Salir")

                opcion = input("Seleccione una opción: ")
                if opcion == "1":
                    break
                elif opcion == "2":
                    fecha_inicio, fecha_fin = elegir_rango_fechas(ds)
                elif opcion == "3":
                    break
                elif opcion == "4":
                    print("Programa finalizado.")
                    return
                else:
                    print("Opción no válida. Intente nuevamente.")


if __name__ == "__main__":
    menu_principal()
