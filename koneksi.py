import mysql.connector

try:
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="dw_ecommerce"
    )

    if conn.is_connected():
        print("✅ BERHASIL TERHUBUNG ke MySQL!")
        print("Versi MySQL Server:", conn.server_info)
        
        cursor = conn.cursor()
        cursor.execute("SHOW TABLES;")
        print("Daftar tabel:", cursor.fetchall())
        cursor.close()

except mysql.connector.Error as err:
    print("❌ GAGAL TERHUBUNG:", err)

finally:
    if 'conn' in locals() and conn.is_connected():
        conn.close()
        print("Koneksi ditutup.")